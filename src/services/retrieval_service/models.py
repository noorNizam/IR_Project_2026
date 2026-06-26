"""Pydantic models for the Retrieval Service."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class SearchRequest(BaseModel):
    """Request model for the ``/search`` endpoint.

    Parameters
    ----------
    query : str
        The search query string.
    top_k : int, optional
        Maximum number of results (default 10, max 1000).
    scorer : str, optional
        Scoring method: ``"bm25"`` or ``"tfidf"`` (default ``"bm25"``).
    scorer_kwargs : Dict[str, float], optional
        Additional keyword arguments for the scorer.
    """

    query: str = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, le=1000)
    scorer: str = Field("bm25", pattern="^(bm25|tfidf)$")
    scorer_kwargs: Dict[str, float] = Field(default_factory=dict)


class SearchResult(BaseModel):
    """A single search result.

    Parameters
    ----------
    doc_id : str
        External document ID (e.g. ``"S51530f3f-Ad9a140f"``).
    score : float
        Relevance score.
    text : str or None
        Document text content (``None`` if unavailable).
    """

    doc_id: str
    score: float
    text: Optional[str] = None


class SearchResponse(BaseModel):
    """Response returned by the ``/search`` endpoint.

    Parameters
    ----------
    query : str
        The original query.
    results : List[SearchResult]
        Ranked list of results.
    total_hits : int
        Number of returned results.
    """

    query: str
    results: List[SearchResult]
    total_hits: int


class BooleanSearchRequest(BaseModel):
    """Request model for the ``/boolean-search`` endpoint.

    Parameters
    ----------
    query : str
        Boolean query string (e.g. ``"cat AND dog"``).
    """

    query: str = Field(..., min_length=1)


class BooleanSearchResponse(BaseModel):
    """Response returned by the ``/boolean-search`` endpoint.

    Parameters
    ----------
    query : str
        The original query.
    results : List[str]
        Matching external document IDs.
    total_hits : int
        Number of matching documents.
    """

    query: str
    results: List[str]
    total_hits: int


class HybridSearchRequest(BaseModel):
    """Request model for the ``/hybrid-search`` endpoint.

    Parameters
    ----------
    query : str
        The search query string.
    top_k : int, optional
        Maximum number of results (default 10).
    scorer : str, optional
        Model type: ``embedding``, ``serial_hybrid``, or
        ``parallel_hybrid`` (default ``embedding``).
    scorer_kwargs : Dict[str, float], optional
        Additional keyword arguments for BM25 (k1, b).
    hybrid_config : Dict[str, object], optional
        Hybrid-specific configuration.
    """

    query: str = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, le=1000)
    scorer: str = Field(
        "embedding",
        pattern="^(embedding|serial_hybrid|parallel_hybrid)$",
    )
    scorer_kwargs: Dict[str, float] = Field(default_factory=dict)
    hybrid_config: Dict[str, object] = Field(default_factory=dict)


class StatsResponse(BaseModel):
    """Response returned by the ``/stats`` endpoint.

    Parameters
    ----------
    doc_count : int
        Number of documents in the index.
    term_count : int
        Number of terms in the vocabulary.
    avgdl : float
        Average document length (in tokens).
    """

    doc_count: int
    term_count: int
    avgdl: float


class HealthResponse(BaseModel):
    """Response returned by the ``/health`` endpoint.

    Parameters
    ----------
    status : str
        Service status (``"ok"`` or ``"error"``).
    service : str
        Service name.
    loaded : bool
        Whether the index is loaded.
    doc_count : int
        Number of indexed documents.
    """

    status: str
    service: str
    loaded: bool
    doc_count: int


# ---------------------------------------------------------------------------
# Cluster models
# ---------------------------------------------------------------------------


class ClusterRequest(BaseModel):
    """Request model for the ``/cluster`` endpoint.

    Parameters
    ----------
    representation : str, optional
        Feature type: ``"tfidf"`` or ``"embedding"`` (default ``"tfidf"``).
    n_clusters : int, optional
        Number of clusters (default 10, min 2).
    rebuild : bool, optional
        Force re-clustering if a cached engine exists (default ``False``).
    top_terms : int, optional
        Number of top terms per cluster (default 10).
    """

    representation: str = Field("tfidf", pattern="^(tfidf|embedding)$")
    n_clusters: int = Field(10, ge=2, le=100)
    rebuild: bool = False
    top_terms: int = Field(10, ge=1, le=50)


class ClusterInfo(BaseModel):
    """A single cluster description.

    Parameters
    ----------
    cluster_id : int
        Cluster index.
    size : int
        Number of documents in this cluster.
    top_terms : List[str]
        Top discriminative terms.
    sample_docs : List[SearchResult]
        Representative documents.
    """

    cluster_id: int
    size: int
    top_terms: List[str]
    sample_docs: List[SearchResult]


class ClusterResponse(BaseModel):
    """Response returned by the ``/cluster`` endpoint.

    Parameters
    ----------
    status : str
        ``"ok"`` for a fresh clustering, ``"cached"`` if a cached
        engine was found and reused.
    representation : str
        The feature representation used.
    n_clusters : int
        Number of clusters.
    n_docs : int
        Number of clustered documents.
    inertia : float
        K-Means inertia (sum of squared distances).
    clusters : List[ClusterInfo]
        Per-cluster information.
    """

    status: str
    representation: str
    n_clusters: int
    n_docs: int
    inertia: float
    clusters: List[ClusterInfo]


class ClusterDetailRequest(BaseModel):
    """Request model for the ``/cluster/{cluster_id}`` endpoint.

    Parameters
    ----------
    top_k : int, optional
        Maximum number of documents to return (default 100).
    """

    top_k: int = Field(100, ge=1, le=1000)


class ClusterDetailResponse(BaseModel):
    """Response returned by the ``/cluster/{cluster_id}`` endpoint.

    Parameters
    ----------
    cluster_id : int
        Cluster index.
    size : int
        Total documents in this cluster.
    top_terms : List[str]
        Top discriminative terms.
    documents : List[SearchResult]
        Documents in this cluster (paginated by *top_k*).
    """

    cluster_id: int
    size: int
    top_terms: List[str]
    documents: List[SearchResult]


class ClusterSummaryResponse(BaseModel):
    """Response returned by the ``/cluster-summary`` endpoint.

    Parameters
    ----------
    n_clusters : int
        Number of clusters.
    n_docs : int
        Number of clustered documents.
    representation : str
        The feature representation used.
    clusters : List[dict]
        Minimal per-cluster info (``cluster_id``, ``size``, ``top_terms``).
    """

    n_clusters: int
    n_docs: int
    representation: str
    clusters: List[dict]


class TopicsRequest(BaseModel):
    """Request model for the ``/topics`` endpoint.

    Parameters
    ----------
    n_topics : int, optional
        Number of topics (default 10).
    method : str, optional
        ``"lda"`` or ``"nmf"`` (default ``"lda"``).
    top_terms : int, optional
        Terms per topic (default 10).
    """

    n_topics: int = Field(10, ge=2, le=100)
    method: str = Field("lda", pattern="^(lda|nmf)$")
    top_terms: int = Field(10, ge=1, le=50)


class TopicsResponse(BaseModel):
    """Response returned by the ``/topics`` endpoint.

    Parameters
    ----------
    method : str
        Topic modeling method used.
    n_topics : int
        Number of topics.
    topics : List[dict]
        Each entry has ``topic_id`` and ``top_terms`` keys.
    """

    method: str
    n_topics: int
    topics: List[dict]
