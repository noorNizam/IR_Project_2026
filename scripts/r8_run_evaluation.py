"""R8 consolidated evaluation runner.

Single tokenisation pass (parallel + cached), reused by all 10 models.
- BM25 variants consume pre-tokenised lists.
- TF-IDF consumes pre-processed text (tokens joined with space, whitespace
  tokenizer) — avoids redundant NLTK calls inside TfidfVectorizer.
- Embedding model uses the pre-loaded Word2Vec / doc embeddings.
"""

import json
import logging
import multiprocessing
import pickle
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import csr_matrix

from src.dataloader import ArgsMeDataset
from src.evaluation import evaluate_all
from src.preprocessing import nltk_pipeline
from src.representation import (
    BM25Representation,
    EmbeddingRepresentation,
    ParallelHybridRepresentation,
    SerialHybridRepresentation,
    TfidfRepresentation,
)
from src.representation.embedding import Word2VecEncoder

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

DATA_DIR = Path(__file__).resolve().parent.parent / "argsme_touche2022"
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "reports"
CACHE_DIR = OUTPUT_DIR / ".cache"
CACHE_DIR.mkdir(parents=True, exist_ok=True)

_N_WORKERS = max(1, multiprocessing.cpu_count() - 1)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _tokenize_chunk(texts: List[str]) -> List[List[str]]:
    pipe = nltk_pipeline()
    return [pipe.process(t) for t in texts]


def load_or_tokenise_corpus(corpus_texts: List[str]) -> List[List[str]]:
    """Return tokenised corpus, using disk cache or parallel NLTK."""
    cache_path = CACHE_DIR / "corpus_tokens.pkl"
    if cache_path.exists():
        logger.info("Loading %d cached tokenised docs ...", len(corpus_texts))
        with open(cache_path, "rb") as f:
            return pickle.load(f)

    n_docs = len(corpus_texts)
    chunk_size = max(1, n_docs // _N_WORKERS)
    chunks = [corpus_texts[i:i+chunk_size] for i in range(0, n_docs, chunk_size)]
    logger.info(
        "Tokenising %d docs with %d workers (%d chunks) ...",
        n_docs, _N_WORKERS, len(chunks),
    )
    t0 = time.perf_counter()

    # Use executor.map to preserve chunk order deterministically
    with ProcessPoolExecutor(max_workers=_N_WORKERS) as executor:
        ordered_results = list(executor.map(_tokenize_chunk, chunks))

    all_tokens: List[List[str]] = []
    for chunk_result in ordered_results:
        all_tokens.extend(chunk_result)

    elapsed = time.perf_counter() - t0
    logger.info("Tokenisation complete: %.1f min", elapsed / 60)

    with open(cache_path, "wb") as f:
        pickle.dump(all_tokens, f)
    return all_tokens


def build_preprocessed_corpus(corpus_tokens: List[List[str]]) -> List[str]:
    """Join tokens with a space → one string per doc."""
    cache_path = CACHE_DIR / "preprocessed_text.pkl"
    if cache_path.exists():
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    result = [" ".join(t) for t in corpus_tokens]
    with open(cache_path, "wb") as f:
        pickle.dump(result, f)
    return result


def preprocess_query(query_text: str, pipe=None) -> str:
    """Tokenise a query with NLTK and join back."""
    if pipe is None:
        pipe = nltk_pipeline()
    return " ".join(pipe.process(query_text))


def rank_docs(
    model: Any,
    query_text: str,
    doc_ids: List[str],
    top_k: int,
    is_fast_tfidf: bool,
) -> List[Tuple[str, float]]:
    """Rank **documents** (not features) for any representation type.

    The previous eval branches passed ``model.transform([query])`` straight
    into ``argsort`` — but for TF-IDF that is the query's ``(1, vocab_size)``
    vector and for embeddings the ``(1, dim)`` query vector, so it ranked
    vocabulary terms / embedding dimensions as if they were documents (hence
    the ~0 scores). Each model type must instead compute a per-document score:

    * has ``retrieve()`` (serial/parallel hybrids): use it directly — it
      already returns ``(doc_index, score)`` over documents.
    * TF-IDF: cosine similarity of the query vector against the cached,
      L2-normalised document vectors (dot product == cosine).
    * Embedding: ``get_similarity`` over the pre-computed doc embeddings.
    * Fallback (e.g. BM25): ``transform`` already returns ``(1, n_docs)``
      per-document scores, so argsort over documents is correct.
    """
    if hasattr(model, "retrieve"):
        raw = model.retrieve(query_text, k=top_k)
        return [(doc_ids[int(idx)], float(score)) for idx, score in raw]

    if is_fast_tfidf:
        q_pp = preprocess_query(query_text)
        q_vec = model._vectorizer.transform([q_pp])            # (1, vocab)
        sims = (model._cached_doc_vectors @ q_vec.T).toarray().ravel()  # (n_docs,)
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(doc_ids[int(i)], float(sims[i])) for i in top_indices]

    if isinstance(model, EmbeddingRepresentation):
        q_emb = model.transform([query_text])[0]               # (dim,)
        sims = model.get_similarity(q_emb)                     # (n_docs,)
        top_indices = np.argsort(sims)[::-1][:top_k]
        return [(doc_ids[int(i)], float(sims[i])) for i in top_indices]

    # Fallback: BM25 and anything whose transform() returns (1, n_docs).
    scores = model.transform([query_text])
    top_indices = np.argsort(scores[0])[::-1][:top_k]
    return [(doc_ids[int(i)], float(scores[0][i])) for i in top_indices]


# ---------------------------------------------------------------------------
# Fast TF-IDF wrapper (whitespace tokenizer over pre-processed text)
# ---------------------------------------------------------------------------

class _FastTfidfRepresentation(TfidfRepresentation):
    """TF-IDF that uses a whitespace split tokenizer.

    Expects **pre-processed** text (tokens joined with space) in both
    ``fit`` and ``transform`` — skip the expensive NLTK inside sklearn.
    """

    def __init__(self, max_features: int = 50000):
        super().__init__(max_features=max_features, tokenizer=lambda x: x.split())
        self._vectorizer: TfidfVectorizer = TfidfVectorizer(
            tokenizer=lambda x: x.split(),
            token_pattern=None,
            max_features=max_features,
        )
        self._max_features = max_features


# ---------------------------------------------------------------------------
# Pre-fit base models (sub-model cache for hybrids)
# ---------------------------------------------------------------------------

def _prefit_base_models(
    corpus_texts: List[str],
    corpus_tokens: List[List[str]],
    preprocessed_corpus: List[str],
    n_docs: int,
) -> Dict[str, Any]:
    models: Dict[str, Any] = {}
    EMBEDDINGS_DIR = _proj_root / "data" / "embeddings"
    from gensim.models import Word2Vec

    # ---- BM25 default ----
    logger.info("Building BM25 default (k1=1.5, b=0.75) ...")
    bm25 = BM25Representation()
    bm25._corpus_tokens = corpus_tokens
    bm25._params_changed = True
    bm25._ensure_bm25()
    bm25._is_fitted = True
    models["bm25_default"] = bm25

    # ---- TF-IDF (fast path via preprocessed corpus) ----
    logger.info("Fitting TF-IDF (50K features) via fast whitespace tokenizer ...")
    tfidf = _FastTfidfRepresentation(max_features=50000)
    tfidf._vectorizer.fit(preprocessed_corpus)
    tfidf._is_fitted = True
    logger.info("Pre-computing TF-IDF sparse doc vectors for cached use ...")
    tfidf._cached_doc_vectors = tfidf._vectorizer.transform(preprocessed_corpus)
    models["tfidf_default"] = tfidf

    # ---- Embedding: load pre-trained model ----
    logger.info("Loading pre-trained Word2Vec model ...")
    w2v_path = EMBEDDINGS_DIR / "word2vec.model"
    if not w2v_path.exists():
        logger.warning(
            "Pre-trained Word2Vec not found at %s; training from scratch ...",
            w2v_path,
        )
        emb = EmbeddingRepresentation(encoder="word2vec", tokenizer=lambda x: x.split())
        emb.fit(preprocessed_corpus)
        models["embedding_word2vec"] = emb
    else:
        w2v_model = Word2Vec.load(str(w2v_path))
        encoder = Word2VecEncoder(tokenizer=nltk_pipeline().process)
        encoder._model = w2v_model

        emb = EmbeddingRepresentation(encoder="word2vec", tokenizer=lambda x: x.split())
        emb._encoder = encoder
        emb._is_fitted = True

        doc_emb_path = EMBEDDINGS_DIR / "doc_embeddings.npy"
        if doc_emb_path.exists():
            logger.info("Loading pre-computed doc embeddings ...")
            emb._doc_embeddings = np.load(str(doc_emb_path))
        else:
            logger.info("Encoding all docs with Word2Vec ...")
            emb._doc_embeddings = encoder.encode(corpus_texts)
            np.save(str(doc_emb_path), emb._doc_embeddings)

        emb._n_docs = n_docs
        models["embedding_word2vec"] = emb

    return models


# ---------------------------------------------------------------------------
# Model evaluation
# ---------------------------------------------------------------------------

def run_model(
    model_name: str,
    model: Any,
    corpus_texts: List[str],
    corpus_tokens: List[List[str]],
    preprocessed_corpus: List[str],
    doc_ids: List[str],
    queries_df: "pd.DataFrame",
    qrels_df: "pd.DataFrame",
    top_k: int = 100,
) -> Dict[str, Any]:
    import pandas as pd

    logger.info("=" * 60)
    logger.info("Evaluating model: %s", model_name)

    fit_start = time.perf_counter()
    if not getattr(model, "_is_fitted", False):
        model.fit(corpus_texts)
    else:
        if hasattr(model, "_corpus_docs"):
            model._corpus_docs = corpus_texts
    fit_time = time.perf_counter() - fit_start
    logger.info("Fit time: %.3f sec (0 if already pre-fitted)", fit_time)

    query_start = time.perf_counter()

    all_results: Dict[str, List[Tuple[str, float]]] = {}
    is_fast_tfidf = isinstance(model, _FastTfidfRepresentation)

    for _, q_row in queries_df.iterrows():
        qid = str(q_row["query_id"])
        query_text = q_row["title"]
        all_results[qid] = rank_docs(
            model, query_text, doc_ids, top_k, is_fast_tfidf
        )

    query_time = time.perf_counter() - query_start
    logger.info(
        "Query time: %.3f sec (%.4f sec/query)",
        query_time,
        query_time / len(queries_df),
    )

    metrics = evaluate_all(all_results, qrels_df, ks=(5, 10, 20))

    return {
        "model": model_name,
        "fit_time_sec": round(fit_time, 3),
        "query_time_sec": round(query_time, 3),
        "avg_query_time_sec": round(query_time / len(queries_df), 5),
        "num_docs": len(corpus_texts),
        "num_queries": len(queries_df),
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
    }


def run_per_query(
    model: Any,
    model_name: str,
    corpus_texts: List[str],
    corpus_tokens: List[List[str]],
    preprocessed_corpus: List[str],
    doc_ids: List[str],
    queries_df: "pd.DataFrame",
    qrels_df: "pd.DataFrame",
    top_k: int = 10,
) -> Dict[str, Dict[str, float]]:
    import pandas as pd
    from src.evaluation import precision_at_k, recall_at_k, average_precision, ndcg_at_k

    if not getattr(model, "_is_fitted", False):
        model.fit(corpus_texts)
    is_fast_tfidf = isinstance(model, _FastTfidfRepresentation)

    qrels_relevant: Dict[str, set] = {}
    qrels_scores: Dict[str, Dict[str, float]] = {}
    for qid, group in qrels_df.groupby("query_id"):
        qid_s = str(qid)
        qrels_relevant[qid_s] = set()
        qrels_scores[qid_s] = {}
        for _, row in group.iterrows():
            doc_id = str(row["doc_id"])
            rel = float(row["relevance"])
            qrels_relevant[qid_s].add(doc_id)
            qrels_scores[qid_s][doc_id] = rel

    per_query: Dict[str, Dict[str, float]] = {}
    for _, q_row in queries_df.iterrows():
        qid = str(q_row["query_id"])
        query_text = q_row["title"]

        results_list = rank_docs(
            model, query_text, doc_ids, top_k, is_fast_tfidf
        )

        retrieved_ids = [str(did) for did, _ in results_list]
        relevant = qrels_relevant.get(qid, set())
        rel_scores = qrels_scores.get(qid, {})
        total_rel = len(relevant)

        p = precision_at_k(retrieved_ids, relevant, top_k)
        r = recall_at_k(retrieved_ids, relevant, top_k, total_rel) if total_rel > 0 else 0.0
        ap = average_precision(retrieved_ids, relevant) if total_rel > 0 else 0.0
        ndcg = ndcg_at_k(retrieved_ids, rel_scores, top_k)

        per_query[qid] = {
            f"P@{top_k}": round(p, 4),
            f"R@{top_k}": round(r, 4),
            "AP": round(ap, 4),
            f"nDCG@{top_k}": round(ndcg, 4),
            "num_relevant": total_rel,
            "num_retrieved": len(retrieved_ids),
        }

    return {model_name: per_query}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    logger.info("Loading dataset from %s ...", DATA_DIR)
    dataset = ArgsMeDataset(str(DATA_DIR))
    queries_df = dataset.load_queries()
    qrels_df = dataset.load_qrels(strategy="mean")
    logger.info("Loaded %d queries, %d qrels rows", len(queries_df), len(qrels_df))

    # ---- Build corpus ONCE ----
    logger.info("Loading corpus (365K docs) ...")
    corpus_start = time.perf_counter()
    corpus_texts: List[str] = []
    doc_ids: List[str] = []
    for doc in dataset.iter_docs():
        corpus_texts.append(dataset.build_index_text(doc))
        doc_ids.append(doc["doc_id"])
    corpus_time = time.perf_counter() - corpus_start
    logger.info("Corpus loaded: %d docs in %.1f sec", len(corpus_texts), corpus_time)

    # ---- Tokenise & preprocess ONCE ----
    corpus_tokens = load_or_tokenise_corpus(corpus_texts)
    preprocessed_corpus = build_preprocessed_corpus(corpus_tokens)

    # ---- Pre-fit base models ----
    base = _prefit_base_models(corpus_texts, corpus_tokens, preprocessed_corpus, len(corpus_texts))

    # ---- Build all model instances ----
    EVAL_MODELS: List[Tuple[str, Any]] = [
        ("bm25_default", base["bm25_default"]),
        ("bm25_1.2_0.5", BM25Representation(k1=1.2, b=0.5)),
        ("bm25_2.0_0.8", BM25Representation(k1=2.0, b=0.8)),
        ("tfidf_default", base["tfidf_default"]),
        ("embedding_word2vec", base["embedding_word2vec"]),
        (
            "serial_hybrid_bm25_w2v",
            SerialHybridRepresentation(
                name="serial_hybrid_bm25_w2v",
                first_stage=base["bm25_default"],
                second_stage=base["embedding_word2vec"],
                top_n=200,
            ),
        ),
        (
            "serial_hybrid_tfidf_w2v",
            SerialHybridRepresentation(
                name="serial_hybrid_tfidf_w2v",
                first_stage=base["tfidf_default"],
                second_stage=base["embedding_word2vec"],
                top_n=200,
            ),
        ),
        (
            "parallel_hybrid_rrf",
            ParallelHybridRepresentation(
                name="parallel_hybrid_rrf",
                models=[base["tfidf_default"], base["bm25_default"], base["embedding_word2vec"]],
                fusion_method="rrf",
            ),
        ),
        (
            "parallel_hybrid_combsum",
            ParallelHybridRepresentation(
                name="parallel_hybrid_combsum",
                models=[base["tfidf_default"], base["bm25_default"], base["embedding_word2vec"]],
                fusion_method="combsum",
            ),
        ),
        (
            "parallel_hybrid_combmnz",
            ParallelHybridRepresentation(
                name="parallel_hybrid_combmnz",
                models=[base["tfidf_default"], base["bm25_default"], base["embedding_word2vec"]],
                fusion_method="combmnz",
            ),
        ),
    ]

    # ---- Fit BM25 variants (reuse cached tokens) ----
    for name, model in EVAL_MODELS:
        if name in ("bm25_1.2_0.5", "bm25_2.0_0.8"):
            logger.info("Fitting %s with cached tokens ...", name)
            model._corpus_tokens = corpus_tokens
            model._params_changed = True
            model._ensure_bm25()
            model._is_fitted = True

    # ---- Mark hybrid models as fitted (sub-models already pre-fitted) ----
    for name, model in EVAL_MODELS:
        if name.startswith("serial_hybrid"):
            model._is_fitted = True
            model._corpus_size = len(corpus_texts)
            # _first_stage and _second_stage are the pre-fitted base models
            # — do NOT call fit() which would re-tokenize all 365K docs.
        elif name.startswith("parallel_hybrid"):
            model._is_fitted = True
            model._corpus_docs = corpus_texts
            model._n_docs = len(corpus_texts)
            model._doc_representations = {}

    # ---- Run all models ----
    all_results: List[Dict[str, Any]] = []
    per_query_all: Dict[str, Dict[str, Dict[str, float]]] = {}

    for model_name, model in EVAL_MODELS:
        result = run_model(
            model_name, model,
            corpus_texts, corpus_tokens, preprocessed_corpus,
            doc_ids, queries_df, qrels_df, top_k=100,
        )
        all_results.append(result)

        if model_name in (
            "bm25_default", "tfidf_default", "embedding_word2vec",
            "serial_hybrid_bm25_w2v", "parallel_hybrid_rrf",
        ):
            pq = run_per_query(
                model, model_name,
                corpus_texts, corpus_tokens, preprocessed_corpus,
                doc_ids, queries_df, qrels_df, top_k=10,
            )
            per_query_all.update(pq)

    # ---- Save results ----
    all_path = OUTPUT_DIR / "eval_all_models.json"
    with open(all_path, "w", encoding="utf-8") as f:
        json.dump(all_results, f, indent=2)
    logger.info("Saved aggregated results to %s", all_path)

    pq_path = OUTPUT_DIR / "eval_per_query.json"
    with open(pq_path, "w", encoding="utf-8") as f:
        json.dump(per_query_all, f, indent=2)
    logger.info("Saved per-query results to %s", pq_path)

    # ---- Print comparison ----
    from scripts.evaluate_hybrid_models import print_comparison
    print_comparison(all_results)


if __name__ == "__main__":
    main()
