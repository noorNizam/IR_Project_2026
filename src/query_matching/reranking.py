"""Reranking strategies for information retrieval.

Provides :class:`EmbeddingReranker` (dense-embedding-based reranking)
and :class:`RRFReranker` (Reciprocal Rank Fusion of multiple rankings).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Dict, List, Tuple

import numpy as np

from ..representation.embedding import EmbeddingRepresentation
from ..representation.parallel_hybrid import rrf_fusion


# ---------------------------------------------------------------------------
# Abstract base
# ---------------------------------------------------------------------------


class Reranker(ABC):
    """Abstract base class for reranking strategies."""

    @abstractmethod
    def rerank(
        self,
        query: str,
        initial_results: List[Tuple[int, float]],
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Rerank the initial results for *query*.

        Parameters
        ----------
        query : str
            The raw query string.
        initial_results : List[Tuple[int, float]]
            ``(doc_id, score)`` pairs from an initial retrieval run,
            sorted by descending score.
        top_k : int, default=10
            Maximum number of results to return.

        Returns
        -------
        List[Tuple[int, float]]
            Reranked ``(doc_id, score)`` pairs, sorted by descending
            score.
        """
        ...


# ---------------------------------------------------------------------------
# EmbeddingReranker
# ---------------------------------------------------------------------------


class EmbeddingReranker(Reranker):
    """Rerank results using dense embedding similarity.

    Parameters
    ----------
    embedding_repr : EmbeddingRepresentation
        A fitted ``EmbeddingRepresentation``.
    top_n_rerank : int, default=100
        Number of top initial results to consider for reranking.
    fusion_strategy : str, default="replace"
        How to combine original and embedding scores.  One of
        ``"replace"``, ``"weighted_sum"``, or ``"rrf"``.
    fusion_lambda : float, default=0.5
        Weight for embedding scores when ``fusion_strategy="weighted_sum"``.
    rrf_k : int, default=60
        RRF constant when ``fusion_strategy="rrf"``.
    """

    def __init__(
        self,
        embedding_repr: EmbeddingRepresentation,
        top_n_rerank: int = 100,
        fusion_strategy: str = "replace",
        fusion_lambda: float = 0.5,
        rrf_k: int = 60,
    ) -> None:
        if not embedding_repr.is_fitted:
            raise ValueError(
                "EmbeddingRepresentation is not fitted yet. Call fit() first."
            )
        if fusion_strategy not in ("replace", "weighted_sum", "rrf"):
            raise ValueError(
                f"Unknown fusion_strategy {fusion_strategy!r}. "
                f"Expected 'replace', 'weighted_sum', or 'rrf'."
            )
        self._embedding_repr = embedding_repr
        self._top_n_rerank = top_n_rerank
        self._fusion_strategy = fusion_strategy
        self._fusion_lambda = fusion_lambda
        self._rrf_k = rrf_k

    def rerank(
        self,
        query: str,
        initial_results: List[Tuple[int, float]],
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Rerank *initial_results* using embedding similarity.

        Parameters
        ----------
        query : str
            The raw query string.
        initial_results : List[Tuple[int, float]]
            ``(doc_id, score)`` pairs from an initial retrieval run.
        top_k : int, default=10
            Maximum number of results to return.

        Returns
        -------
        List[Tuple[int, float]]
            Reranked results.

        Raises
        ------
        ValueError
            If ``EmbeddingRepresentation`` has not been fitted.
        """
        if not initial_results:
            return []

        top_n = min(self._top_n_rerank, len(initial_results))
        candidates = initial_results[:top_n]
        candidate_ids = [doc_id for doc_id, _ in candidates]

        # Encode the query
        q_emb = self._embedding_repr._encoder.encode([query])[0]

        # Check for all-zero query embedding
        q_norm = np.linalg.norm(q_emb)
        if q_norm < 1e-10:
            return initial_results[:top_k]

        q_emb_norm = q_emb / q_norm

        # Compute embedding scores for each candidate
        emb_scores: List[Tuple[int, float]] = []
        for doc_id in candidate_ids:
            d_emb = self._embedding_repr.get_doc_embedding(doc_id)
            d_norm = np.linalg.norm(d_emb)
            if d_norm < 1e-10:
                cos_sim = 0.0
            else:
                cos_sim = float(np.dot(q_emb_norm, d_emb / d_norm))
            emb_scores.append((doc_id, cos_sim))

        if self._fusion_strategy == "replace":
            emb_scores.sort(key=lambda x: -x[1])
            return emb_scores[:top_k]

        elif self._fusion_strategy == "weighted_sum":
            # Build a map of original scores
            orig_score_map: Dict[int, float] = dict(candidates)
            fused: List[Tuple[int, float]] = []
            for doc_id, emb_score in emb_scores:
                orig_score = orig_score_map.get(doc_id, 0.0)
                fused_score = (
                    self._fusion_lambda * emb_score
                    + (1.0 - self._fusion_lambda) * orig_score
                )
                fused.append((doc_id, fused_score))
            fused.sort(key=lambda x: -x[1])
            return fused[:top_k]

        elif self._fusion_strategy == "rrf":
            # Original ranking (by position)
            original_ranking = [doc_id for doc_id, _ in candidates]
            # Embedding ranking (by embedding score desc)
            emb_scores_sorted = sorted(emb_scores, key=lambda x: -x[1])
            emb_ranking = [doc_id for doc_id, _ in emb_scores_sorted]
            fused = rrf_fusion([original_ranking, emb_ranking], k=self._rrf_k)
            return fused[:top_k]

        # Should not reach here
        return initial_results[:top_k]


# ---------------------------------------------------------------------------
# RRFReranker
# ---------------------------------------------------------------------------


class RRFReranker(Reranker):
    """Reranker using Reciprocal Rank Fusion of multiple rankings.

    The single-ranking ``rerank`` method is a passthrough (nothing to
    fuse).  Use ``rerank_multiple`` to fuse two or more separate
    rankings.

    Parameters
    ----------
    rrf_k : int, default=60
        RRF constant.
    """

    def __init__(self, rrf_k: int = 60) -> None:
        self._rrf_k = rrf_k

    def rerank(
        self,
        query: str,
        initial_results: List[Tuple[int, float]],
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Passthrough: returns *initial_results* limited to *top_k*.

        Parameters
        ----------
        query : str
            The raw query string (unused).
        initial_results : List[Tuple[int, float]]
            ``(doc_id, score)`` pairs from an initial retrieval run.
        top_k : int, default=10
            Maximum number of results to return.

        Returns
        -------
        List[Tuple[int, float]]
            ``initial_results[:top_k]``.
        """
        return initial_results[:top_k]

    def rerank_multiple(
        self,
        rankings: List[List[Tuple[int, float]]],
        top_k: int = 10,
    ) -> List[Tuple[int, float]]:
        """Fuse multiple rankings using RRF.

        Parameters
        ----------
        rankings : List[List[Tuple[int, float]]]
            A list of rankings, each being ``(doc_id, score)`` pairs
            sorted by descending score.
        top_k : int, default=10
            Maximum number of results to return.

        Returns
        -------
        List[Tuple[int, float]]
            ``(doc_id, rrf_score)`` pairs sorted by descending RRF
            score.
        """
        if not rankings:
            return []

        if len(rankings) == 1:
            return rankings[0][:top_k]

        # Strip scores to get doc ID lists
        doc_id_lists: List[List[int]] = [
            [doc_id for doc_id, _ in ranking] for ranking in rankings
        ]

        fused = rrf_fusion(doc_id_lists, k=self._rrf_k)
        return fused[:top_k]
