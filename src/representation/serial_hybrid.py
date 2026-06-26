"""Serial (two-stage) hybrid retrieval pipeline.

First stage: fast retrieval (e.g. BM25) to narrow candidate set.
Second stage: re-ranking (e.g. embedding similarity) on candidates.
"""

import logging
import warnings
from typing import List, Optional, Tuple

import numpy as np

from .base import BaseRepresentation
from .bm25 import BM25Representation
from .embedding import EmbeddingRepresentation

logger = logging.getLogger(__name__)


class SerialHybridRepresentation(BaseRepresentation):
    """Two-stage retrieval: first-stage narrows candidates, second-stage
    re-ranks them.

    Parameters
    ----------
    name : str, default="serial_hybrid"
        A human-readable name for this representation.
    first_stage : BaseRepresentation, optional
        The first-stage retrieval model.  Defaults to
        :class:`BM25Representation`.
    second_stage : BaseRepresentation, optional
        The second-stage re-ranking model.  Defaults to
        :class:`EmbeddingRepresentation` with a Word2Vec encoder.
    top_n : int, default=100
        Number of candidates to retain from the first stage.
        If *top_n* exceeds the corpus size, it is clamped with a
        warning.

    Attributes
    ----------
    _corpus_size : int
        Size of the fitted corpus.
    """

    def __init__(
        self,
        name: str = "serial_hybrid",
        first_stage: Optional[BaseRepresentation] = None,
        second_stage: Optional[BaseRepresentation] = None,
        top_n: int = 100,
    ) -> None:
        super().__init__(name=name)
        if first_stage is None:
            first_stage = BM25Representation()
        if second_stage is None:
            second_stage = EmbeddingRepresentation(encoder="word2vec")
        self._first_stage = first_stage
        self._second_stage = second_stage
        self._top_n = top_n
        self._corpus_size: int = 0

    def fit(self, docs: List[str]) -> "SerialHybridRepresentation":
        """Fit both stages on the same corpus.

        Parameters
        ----------
        docs : List[str]
            The corpus of raw text documents.

        Returns
        -------
        SerialHybridRepresentation
            The fitted instance.

        Raises
        ------
        ValueError
            If *docs* is empty.
        """
        if len(docs) == 0:
            raise ValueError("Empty corpus: cannot fit SerialHybridRepresentation.")
        self._corpus_size = len(docs)
        self._first_stage.fit(docs)
        self._second_stage.fit(docs)
        self._is_fitted = True
        return self

    def transform(self, docs: List[str]) -> np.ndarray:
        """Not supported for serial hybrid retrieval.

        Raises
        ------
        NotImplementedError
            Always, because this is a retrieval pipeline, not a
            vectorizer.
        """
        raise NotImplementedError(
            "SerialHybridRepresentation is a retrieval pipeline and does "
            "not support transform(). Use retrieve() instead."
        )

    def _first_stage_doc_scores(self, query: str) -> np.ndarray:
        """Per-document scores when the first stage is TF-IDF or embedding.

        ``transform`` on those models returns a query feature/embedding vector,
        not document scores, so compute the document similarities explicitly:

        * Embedding: cosine via ``get_similarity`` over the fitted doc
          embeddings.
        * TF-IDF: cosine of the (L2-normalised) query vector against the cached
          document vectors.
        """
        fs = self._first_stage
        if hasattr(fs, "get_similarity") and getattr(fs, "_doc_embeddings", None) is not None:
            q_emb = fs.transform([query])[0]
            return np.asarray(fs.get_similarity(q_emb))
        cached = getattr(fs, "_cached_doc_vectors", None)
        if cached is not None:
            q_vec = fs.transform([query], sparse_output=True)
            return np.asarray((cached @ q_vec.T).toarray()).ravel()
        raise ValueError(
            "Serial hybrid first stage does not expose per-document scores "
            "(no get_similarity/_doc_embeddings and no _cached_doc_vectors)."
        )

    def retrieve(
        self, query: str, k: int = 10
    ) -> List[Tuple[int, float]]:
        """Run two-stage retrieval for a query.

        Stage 1: get top-*top_n* candidates from the first-stage model.
        Stage 2: re-rank candidates using the second-stage model.

        Parameters
        ----------
        query : str
            Raw text query.
        k : int, default=10
            Number of final results to return.

        Returns
        -------
        List[Tuple[int, float]]
            List of ``(doc_index, score)`` tuples sorted by score
            descending.

        Raises
        ------
        ValueError
            If the model is not fitted, or if *top_n* is 0.
        """
        if not self._is_fitted:
            raise ValueError(
                "SerialHybridRepresentation is not fitted yet. Call fit() first."
            )
        if self._top_n == 0:
            raise ValueError(
                "top_n must be > 0 for serial hybrid retrieval."
            )

        # Clamp top_n to corpus size
        top_n = self._top_n
        if top_n > self._corpus_size:
            warnings.warn(
                f"top_n={top_n} exceeds corpus size {self._corpus_size}; "
                f"clamping to {self._corpus_size}.",
                stacklevel=2,
            )
            top_n = self._corpus_size

        # ---- Stage 1: first-stage retrieval ----
        # We need per-document scores from the first stage. BM25's
        # ``transform`` returns a ``(1, n_docs)`` score vector, but TF-IDF and
        # embedding ``transform`` return the query's ``(1, vocab)`` / ``(1, dim)``
        # vector — argsorting that ranks terms/dimensions, not documents. Detect
        # that case by shape and compute real per-document similarities instead.
        first_scores = np.asarray(self._first_stage.transform([query])[0])
        if first_scores.shape[0] != self._corpus_size:
            first_scores = self._first_stage_doc_scores(query)
        candidate_indices = np.argsort(first_scores)[::-1][:top_n]

        if len(candidate_indices) == 0:
            return []

        # ---- Stage 2: second-stage re-ranking ----
        # Get embeddings for candidate docs and compute similarity
        # with the query embedding.
        query_emb = self._second_stage._encoder.encode([query])[0]
        candidate_embs = self._second_stage._doc_embeddings[candidate_indices]

        # Cosine similarity
        query_norm = query_emb / (np.linalg.norm(query_emb) + 1e-10)
        cand_norms = np.linalg.norm(candidate_embs, axis=1, keepdims=True)
        cand_normed = candidate_embs / (cand_norms + 1e-10)
        second_scores: np.ndarray = cand_normed @ query_norm

        # Sort candidates by second-stage score
        reranked_order = np.argsort(second_scores)[::-1][:k]
        results = [
            (int(candidate_indices[idx]), float(second_scores[idx]))
            for idx in reranked_order
        ]
        return results
