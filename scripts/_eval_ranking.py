"""Correct document ranking for the offline evaluation scripts.

Historically the eval scripts called ``model.transform([query])`` and argsorted
the result as if it were per-document scores. That is only true for BM25
(``transform`` → ``(1, n_docs)``); for TF-IDF it is the query's
``(1, vocab_size)`` vector and for embeddings the ``(1, dim)`` query vector, so
the old code ranked vocabulary terms / embedding dimensions as documents — the
cause of the ~0 TF-IDF/embedding scores.

``rank_docs`` computes a genuine per-document score for every model type.
"""

from __future__ import annotations

from typing import Any, List, Optional, Tuple

import numpy as np


def rank_docs(
    model: Any,
    query_text: str,
    doc_ids: List[str],
    top_k: int,
    tfidf_doc_vecs: Optional[Any] = None,
) -> List[Tuple[str, float]]:
    """Return ``[(external_doc_id, score)]`` ranked over documents.

    Parameters
    ----------
    model : Any
        A fitted representation (BM25 / TF-IDF / Embedding) or a hybrid that
        exposes ``retrieve``.
    query_text : str
        Raw query string.
    doc_ids : List[str]
        External document IDs, indexed by internal document position.
    top_k : int
        Number of results to return.
    tfidf_doc_vecs : scipy.sparse matrix, optional
        Pre-computed ``(n_docs, vocab)`` TF-IDF document matrix. Required only
        when *model* is a ``TfidfRepresentation`` (compute it once per run with
        ``model.transform(corpus, sparse_output=True)``).
    """
    # Hybrids (and anything else) that already rank documents.
    if hasattr(model, "retrieve"):
        raw = model.retrieve(query_text, k=top_k)
        return [(doc_ids[int(idx)], float(score)) for idx, score in raw]

    # Embedding: cosine via get_similarity over the fitted doc embeddings.
    if hasattr(model, "get_similarity") and getattr(model, "_doc_embeddings", None) is not None:
        q_emb = model.transform([query_text])[0]
        sims = np.asarray(model.get_similarity(q_emb))
        top = np.argsort(sims)[::-1][:top_k]
        return [(doc_ids[int(i)], float(sims[i])) for i in top]

    # TF-IDF: cosine of the query vector against the cached doc vectors
    # (sklearn TF-IDF is L2-normalised, so dot product == cosine).
    if tfidf_doc_vecs is not None:
        q_vec = model.transform([query_text], sparse_output=True)
        sims = np.asarray((tfidf_doc_vecs @ q_vec.T).toarray()).ravel()
        top = np.argsort(sims)[::-1][:top_k]
        return [(doc_ids[int(i)], float(sims[i])) for i in top]

    # Fallback: BM25 and anything whose transform() returns (1, n_docs).
    scores = model.transform([query_text])
    top = np.argsort(scores[0])[::-1][:top_k]
    return [(doc_ids[int(i)], float(scores[0][i])) for i in top]
