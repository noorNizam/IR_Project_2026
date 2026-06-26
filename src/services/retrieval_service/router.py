"""FastAPI router for the Retrieval Service."""

from __future__ import annotations

import logging
from typing import List, Optional, Tuple

from fastapi import APIRouter, HTTPException

from src.indexing.boolean_retrieval import BooleanRetrieval
from src.query_matching.clustering import ClusterEngine

from .config import SERVICE_NAME
from .loader import get_state
from .models import (
    BooleanSearchRequest,
    BooleanSearchResponse,
    ClusterDetailRequest,
    ClusterDetailResponse,
    ClusterRequest,
    ClusterResponse,
    ClusterSummaryResponse,
    HealthResponse,
    HybridSearchRequest,
    SearchRequest,
    SearchResult,
    SearchResponse,
    StatsResponse,
    TopicsRequest,
    TopicsResponse,
)

router = APIRouter()

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Lazy TF-IDF cache for parallel hybrid
# ---------------------------------------------------------------------------
_tfidf_cache: Optional["TfidfRepresentation"] = None  # type: ignore[name-defined]


def _get_tfidf(state) -> "TfidfRepresentation":  # type: ignore[name-defined]
    """Return a TF-IDF representation fitted on the corpus, caching it
    after the first call so that subsequent requests reuse it.

    Also pre-computes and caches the sparse doc-vector matrix on the
    model instance so that :class:`ParallelHybridRepresentation` does
    not need to re-transform the full corpus on every request.
    """
    global _tfidf_cache
    if _tfidf_cache is not None:
        return _tfidf_cache

    from src.representation.tfidf import TfidfRepresentation

    texts = state.corpus_texts
    if not texts:
        raise HTTPException(
            status_code=503,
            detail=(
                "TF-IDF model not available — corpus text was not "
                "loaded at startup for hybrid search."
            ),
        )
    tfidf = TfidfRepresentation(max_features=50000)
    tfidf.fit(texts)
    # Pre-compute sparse doc vectors (fits in ~150 MB as CSR) so that
    # every parallel-hybrid request doesn't re-tokenize 365K docs.
    tfidf._cached_doc_vectors = tfidf.transform(texts, sparse_output=True)
    _tfidf_cache = tfidf
    return tfidf


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _require_loaded():
    """Check that the index is loaded; raise 503 if not.

    Returns
    -------
    RetrievalServiceState
        The loaded service state.

    Raises
    ------
    HTTPException
        With status 503 if the index is not loaded.
    """
    state = get_state()
    if not state.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Index not loaded yet. Service may still be starting.",
        )
    return state


def _to_external(state, doc_id: int) -> str:
    """Map an internal doc ID to its external string ID.

    Parameters
    ----------
    state : RetrievalServiceState
        The loaded service state.
    doc_id : int
        Internal document ID.

    Returns
    -------
    str
        External document ID, falling back to ``str(doc_id)`` if the
        mapping is unavailable.
    """
    try:
        return state.index.doc_id_mapping._to_external[doc_id]
    except (AttributeError, KeyError):
        return str(doc_id)


def _build_search_response(
    query: str,
    results: List[Tuple[int, float]],
    state: object,
) -> SearchResponse:
    """Wrap a list of ``(internal_doc_id, score)`` pairs into a
    :class:`SearchResponse` with external doc IDs and document text."""
    texts = getattr(state, "corpus_texts", None)
    search_results = [
        SearchResult(
            doc_id=_to_external(state, doc_id),
            score=score,
            text=texts[doc_id] if texts and doc_id < len(texts) else None,
        )
        for doc_id, score in results
    ]
    return SearchResponse(
        query=query,
        results=search_results,
        total_hits=len(search_results),
    )


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------


@router.post("/search", response_model=SearchResponse)
def search(req: SearchRequest) -> SearchResponse:
    """Run a ranked retrieval search.

    Parameters
    ----------
    req : SearchRequest
        The search request with query, top_k, scorer settings.

    Returns
    -------
    SearchResponse
        Ranked results.
    """
    state = _require_loaded()
    results: List[Tuple[int, float]] = state.query_processor.search(
        query=req.query,
        top_k=req.top_k,
        scorer=req.scorer,
        **req.scorer_kwargs,
    )
    return _build_search_response(req.query, results, state)


@router.post("/hybrid-search", response_model=SearchResponse)
def hybrid_search(req: HybridSearchRequest) -> SearchResponse:
    """Run a hybrid or embedding-based search.

    Uses the pre-fitted models cached in the service state (BM25,
    Word2Vec embeddings) so the corpus is **not** re-read from disk
    on every request.

    Parameters
    ----------
    req : HybridSearchRequest
        The search parameters.

    Returns
    -------
    SearchResponse
        Ranked results.
    """
    state = _require_loaded()

    import numpy as np

    from src.representation import (
        ParallelHybridRepresentation,
        SerialHybridRepresentation,
    )

    def _bm25_for_request():
        """Return a BM25 representation honoring per-request ``k1``/``b``.

        When the request carries no override (or the defaults), the shared
        pre-fitted singleton is reused. When ``k1``/``b`` differ, a throwaway
        :class:`BM25Representation` is built that **reuses the cached corpus
        tokens** (no re-tokenisation of the corpus); only the lightweight
        ``BM25Okapi`` scorer is rebuilt lazily on first use. The shared
        singleton is never mutated, so params do not leak across requests.
        """
        base = state.bm25_rep
        if base is None:
            return None
        k1 = req.scorer_kwargs.get("k1")
        b = req.scorer_kwargs.get("b")
        if (k1 is None or k1 == base.k1) and (b is None or b == base.b):
            return base
        from src.representation.bm25 import BM25Representation

        tuned = BM25Representation(
            k1=k1 if k1 is not None else base.k1,
            b=b if b is not None else base.b,
        )
        tuned._corpus_tokens = base._corpus_tokens
        tuned._is_fitted = True
        return tuned

    # ------------------------------------------------------------------
    # 1. Embedding-only search
    # ------------------------------------------------------------------
    if req.scorer == "embedding":
        emb = state.embedding_rep
        if emb is None:
            raise HTTPException(
                status_code=503,
                detail="Embedding model not loaded at startup.",
            )
        query_emb = emb.transform([req.query])[0]               # (dim,) vector
        scores: np.ndarray = emb.get_similarity(query_emb)      # (n_docs,) array
        top_indices = np.argsort(scores)[::-1][: req.top_k]
        results: list[tuple[int, float]] = [
            (int(idx), float(scores[idx])) for idx in top_indices
        ]
        return _build_search_response(req.query, results, state)

    # ------------------------------------------------------------------
    # 2. Serial hybrid  (first-stage → second-stage re-ranking)
    # ------------------------------------------------------------------
    if req.scorer == "serial_hybrid":
        if state.bm25_rep is None:
            raise HTTPException(
                status_code=503,
                detail="BM25 model not loaded at startup.",
            )
        if state.embedding_rep is None:
            raise HTTPException(
                status_code=503,
                detail="Embedding model not loaded at startup.",
            )

        hc = req.hybrid_config
        model = SerialHybridRepresentation(
            name="serial_hybrid",
            first_stage=_bm25_for_request(),
            second_stage=state.embedding_rep,
            top_n=hc.get("top_n", 200),
        )
        model._corpus_size = state.index.doc_count
        model._is_fitted = True
        results = model.retrieve(req.query, k=req.top_k)
        return _build_search_response(req.query, results, state)

    # ------------------------------------------------------------------
    # 3. Parallel hybrid  (multiple models → fusion)
    # ------------------------------------------------------------------
    if req.scorer == "parallel_hybrid":
        hc = req.hybrid_config
        model_names = hc.get("models", ["bm25", "tfidf", "embedding"])
        models = []

        for mn in model_names:
            if mn == "bm25":
                if state.bm25_rep is None:
                    raise HTTPException(
                        status_code=503,
                        detail="BM25 model not loaded at startup.",
                    )
                models.append(_bm25_for_request())

            elif mn == "tfidf":
                models.append(_get_tfidf(state))

            elif mn == "embedding":
                if state.embedding_rep is None:
                    raise HTTPException(
                        status_code=503,
                        detail="Embedding model not loaded at startup.",
                    )
                models.append(state.embedding_rep)

            elif mn in ("embedding_bert", "sbert"):
                if state.bert_embedding_rep is None:
                    raise HTTPException(
                        status_code=503,
                        detail=(
                            "BERT embedding model not available. Run "
                            "scripts/encode_bert_embeddings.py to enable a "
                            "second embedding type in the parallel hybrid."
                        ),
                    )
                models.append(state.bert_embedding_rep)

            else:
                raise HTTPException(
                    status_code=400,
                    detail=f"Unknown parallel hybrid sub-model: {mn}",
                )

        model = ParallelHybridRepresentation(
            name="parallel_hybrid",
            models=models,
            fusion_method=hc.get("fusion", "rrf"),
        )
        model._n_docs = state.index.doc_count
        model._corpus_docs = state.corpus_texts or []
        model._is_fitted = True
        results = model.retrieve(req.query, k=req.top_k)
        return _build_search_response(req.query, results, state)

    # ------------------------------------------------------------------
    # Fallback
    # ------------------------------------------------------------------
    raise HTTPException(
        status_code=400,
        detail=f"Unknown hybrid scorer: {req.scorer}",
    )


# ---------------------------------------------------------------------------
# Cluster / Topic endpoints
# ---------------------------------------------------------------------------

_CLUSTER_CACHE_PATH: str = "data/clusters/cluster_engine.pkl"


def _get_or_build_cluster_engine(
    state, req: ClusterRequest
) -> tuple[ClusterEngine, str]:
    """Return a cached or freshly-built ClusterEngine.

    Parameters
    ----------
    state : RetrievalServiceState
        The loaded service state.
    req : ClusterRequest
        The cluster request parameters.

    Returns
    -------
    tuple[ClusterEngine, str]
        ``(engine, status)`` where *status* is ``"cached"`` or
        ``"ok"``.
    """
    from pathlib import Path

    engine = state.cluster_engine
    cache_path = Path(_CLUSTER_CACHE_PATH)

    if (
        engine is not None
        and not req.rebuild
        and engine.n_clusters == req.n_clusters
        and engine.representation == req.representation
    ):
        return engine, "cached"

    if not req.rebuild and cache_path.is_file():
        try:
            engine = ClusterEngine.load(str(cache_path))
            if (
                engine.n_clusters == req.n_clusters
                and engine.representation == req.representation
            ):
                state.cluster_engine = engine
                return engine, "cached"
        except Exception:
            logger.warning("Failed to load cached ClusterEngine, rebuilding.")

    texts = state.corpus_texts
    if not texts:
        raise HTTPException(
            status_code=503,
            detail="Corpus texts not available for clustering.",
        )

    engine = ClusterEngine(
        n_clusters=req.n_clusters,
        representation=req.representation,
    )

    if req.representation == "embedding" and state.embedding_rep is not None:
        engine.fit(texts, embedding_repr=state.embedding_rep)
    else:
        engine.fit(texts)

    state.cluster_engine = engine
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    engine.save(str(cache_path))
    return engine, "ok"


def _cluster_to_info(
    engine: ClusterEngine,
    state,
    top_terms: int,
) -> list:
    """Build the per-cluster info list for a response."""
    from src.services.retrieval_service.models import ClusterInfo, SearchResult

    external_ids: list[str] = [
        _to_external(state, i) for i in range(state.index.doc_count)
    ]
    top_terms_list = engine.get_top_terms(n_terms=top_terms)
    infos: list = []
    for cid in range(engine.n_clusters_actual):
        doc_indices = engine.get_cluster_docs(cid, external_ids)
        sample = [
            SearchResult(
                doc_id=_to_external(state, i),
                score=0.0,
                text=(
                    state.corpus_texts[i]
                    if state.corpus_texts and i < len(state.corpus_texts)
                    else None
                ),
            )
            for i in doc_indices[:3]
        ]
        infos.append(
            ClusterInfo(
                cluster_id=cid,
                size=len(doc_indices),
                top_terms=[t for t, _ in top_terms_list[cid]],
                sample_docs=sample,
            )
        )
    return infos


@router.post("/cluster", response_model=ClusterResponse)
def cluster(req: ClusterRequest) -> ClusterResponse:
    """Run (or retrieve cached) document clustering.

    Parameters
    ----------
    req : ClusterRequest

    Returns
    -------
    ClusterResponse
    """
    state = _require_loaded()
    engine, status = _get_or_build_cluster_engine(state, req)
    infos = _cluster_to_info(engine, state, req.top_terms)
    return ClusterResponse(
        status=status,
        representation=engine.representation,
        n_clusters=engine.n_clusters_actual,
        n_docs=state.index.doc_count,
        inertia=engine.inertia_,
        clusters=infos,
    )


@router.get("/cluster/{cluster_id}", response_model=ClusterDetailResponse)
def cluster_detail(
    cluster_id: int, req: ClusterDetailRequest = ClusterDetailRequest()
) -> ClusterDetailResponse:
    """Return documents for a specific cluster.

    Parameters
    ----------
    cluster_id : int
        Cluster index.
    req : ClusterDetailRequest

    Returns
    -------
    ClusterDetailResponse
    """
    state = _require_loaded()
    engine = state.cluster_engine
    if engine is None:
        raise HTTPException(
            status_code=404,
            detail="No clustering available. POST /cluster first.",
        )
    if cluster_id < 0 or cluster_id >= engine.n_clusters_actual:
        raise HTTPException(
            status_code=404,
            detail=f"Cluster {cluster_id} not found. "
            f"Valid range: 0–{engine.n_clusters_actual - 1}",
        )

    external_ids: list[str] = [
        _to_external(state, i) for i in range(state.index.doc_count)
    ]
    doc_indices = engine.get_cluster_docs(cluster_id, external_ids)[
        : req.top_k
    ]
    top_terms_list = engine.get_top_terms(n_terms=10)
    documents = [
        SearchResult(
            doc_id=_to_external(state, i),
            score=0.0,
            text=(
                state.corpus_texts[i]
                if state.corpus_texts and i < len(state.corpus_texts)
                else None
            ),
        )
        for i in doc_indices
    ]
    return ClusterDetailResponse(
        cluster_id=cluster_id,
        size=engine.labels[engine.labels == cluster_id].shape[0],
        top_terms=[t for t, _ in top_terms_list[cluster_id]],
        documents=documents,
    )


@router.get("/cluster-summary", response_model=ClusterSummaryResponse)
def cluster_summary() -> ClusterSummaryResponse:
    """Return a lightweight summary of all clusters.

    Returns
    -------
    ClusterSummaryResponse
    """
    state = _require_loaded()
    engine = state.cluster_engine
    if engine is None:
        raise HTTPException(
            status_code=404,
            detail="No clustering available. POST /cluster first.",
        )

    external_ids: list[str] = [
        _to_external(state, i) for i in range(state.index.doc_count)
    ]
    top_terms_list = engine.get_top_terms(n_terms=10)
    clusters_list: list[dict] = []
    for cid in range(engine.n_clusters_actual):
        doc_indices = engine.get_cluster_docs(cid, external_ids)
        clusters_list.append(
            {
                "cluster_id": cid,
                "size": len(doc_indices),
                "top_terms": [t for t, _ in top_terms_list[cid]],
            }
        )
    return ClusterSummaryResponse(
        n_clusters=engine.n_clusters_actual,
        n_docs=state.index.doc_count,
        representation=engine.representation,
        clusters=clusters_list,
    )


@router.post("/topics", response_model=TopicsResponse)
def topics(req: TopicsRequest) -> TopicsResponse:
    """Run topic modeling on the corpus (LDA or NMF).

    Parameters
    ----------
    req : TopicsRequest

    Returns
    -------
    TopicsResponse
    """
    state = _require_loaded()
    texts = state.corpus_texts
    if not texts:
        raise HTTPException(
            status_code=503,
            detail="Corpus texts not available for topic modeling.",
        )

    from src.query_matching.clustering import TopicModelEngine

    engine = TopicModelEngine(
        n_topics=req.n_topics,
        method=req.method,
    )
    engine.fit(texts)
    topic_list = engine.get_topics(n_terms=req.top_terms)
    return TopicsResponse(
        method=req.method,
        n_topics=req.n_topics,
        topics=[
            {"topic_id": t.topic_id, "top_terms": [term for term, _ in t.top_terms]}
            for t in topic_list
        ],
    )


@router.post("/boolean-search", response_model=BooleanSearchResponse)
def boolean_search(req: BooleanSearchRequest) -> BooleanSearchResponse:
    """Run a boolean retrieval search.

    Parameters
    ----------
    req : BooleanSearchRequest
        The boolean query string.

    Returns
    -------
    BooleanSearchResponse
        Matching document IDs.
    """
    state = _require_loaded()
    boolean = BooleanRetrieval(state.index)
    result_ids = boolean.evaluate(req.query)
    external_ids = [_to_external(state, iid) for iid in result_ids]
    return BooleanSearchResponse(
        query=req.query,
        results=external_ids,
        total_hits=len(external_ids),
    )


@router.get("/stats", response_model=StatsResponse)
def stats() -> StatsResponse:
    """Return index statistics.

    Returns
    -------
    StatsResponse
        Document count, term count, and average document length.
    """
    state = _require_loaded()
    return StatsResponse(
        doc_count=state.index.doc_count,
        term_count=len(state.index.vocabulary),
        avgdl=state.index.avgdl,
    )


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return health status.

    Returns
    -------
    HealthResponse
        Service status with loading state.
    """
    state = get_state()
    return HealthResponse(
        status="ok" if state.is_loaded else "loading",
        service=SERVICE_NAME,
        loaded=state.is_loaded,
        doc_count=state.index.doc_count if state.is_loaded else 0,
    )
