"""Parallel hybrid retrieval with score fusion.

Multiple retrieval models run independently and their outputs are
combined using fusion strategies: RRF, CombSUM, or CombMNZ.
"""

import logging
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from scipy.sparse import issparse

from .base import BaseRepresentation
from .bm25 import BM25Representation
from .embedding import EmbeddingRepresentation
from .tfidf import TfidfRepresentation

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Standalone fusion functions
# ---------------------------------------------------------------------------


def rrf_fusion(
    rankings: List[List[int]], k: int = 60
) -> List[Tuple[int, float]]:
    """Fuse ranked lists using Reciprocal Rank Fusion (RRF).

    Parameters
    ----------
    rankings : List[List[int]]
        A list of rankings, where each ranking is a list of document IDs
        ordered by descending score.
    k : int, default=60
        RRF constant.  Must be >= 1; values < 1 are clamped to 1.

    Returns
    -------
    List[Tuple[int, float]]
        List of ``(doc_id, fused_score)`` sorted by fused score
        descending.
    """
    # Clamp k to at least 1
    k = max(k, 1)

    scores: Dict[int, float] = {}
    for ranking in rankings:
        for rank, doc_id in enumerate(ranking, start=1):
            doc_id_int = int(doc_id)
            scores[doc_id_int] = scores.get(doc_id_int, 0.0) + 1.0 / (k + rank)

    sorted_docs: List[Tuple[int, float]] = sorted(
        scores.items(), key=lambda x: x[1], reverse=True
    )
    return sorted_docs


def _minmax_normalize(scores: np.ndarray) -> np.ndarray:
    """Min-max normalise a 1D score array to [0, 1].

    If all scores are identical, returns an array of 0.5.
    """
    min_val = scores.min()
    max_val = scores.max()
    if max_val == min_val:
        return np.full_like(scores, 0.5, dtype=np.float64)
    return (scores - min_val) / (max_val - min_val)


def combsum_fusion(
    score_lists: List[np.ndarray],
) -> List[Tuple[int, float]]:
    """Fuse score lists using CombSUM.

    Each score array is min-max normalised, then summed across models.

    Parameters
    ----------
    score_lists : List[np.ndarray]
        A list of 1D score arrays, each of length ``n_docs``.
        All arrays must have the same length.

    Returns
    -------
    List[Tuple[int, float]]
        List of ``(doc_id, fused_score)`` sorted by fused score
        descending.
    """
    if not score_lists:
        return []

    n_docs = len(score_lists[0])
    fused = np.zeros(n_docs, dtype=np.float64)

    for scores in score_lists:
        fused += _minmax_normalize(scores)

    sorted_docs: List[Tuple[int, float]] = sorted(
        [(int(i), float(fused[i])) for i in range(n_docs)],
        key=lambda x: x[1],
        reverse=True,
    )
    return sorted_docs


def combmnz_fusion(
    score_lists: List[np.ndarray],
) -> List[Tuple[int, float]]:
    """Fuse score lists using CombMNZ.

    Like CombSUM, but multiplies the summed score by the number of
    models that retrieved each document (i.e. have a normalised
    score > 0).

    Parameters
    ----------
    score_lists : List[np.ndarray]
        A list of 1D score arrays, each of length ``n_docs``.

    Returns
    -------
    List[Tuple[int, float]]
        List of ``(doc_id, fused_score)`` sorted by fused score
        descending.
    """
    if not score_lists:
        return []

    n_docs = len(score_lists[0])
    normed_scores = np.zeros((len(score_lists), n_docs), dtype=np.float64)

    for i, scores in enumerate(score_lists):
        normed_scores[i] = _minmax_normalize(scores)

    # Count how many models "retrieved" each doc (normed score > 0)
    nonzero_count = (normed_scores > 0).sum(axis=0)
    # CombSUM sum
    summed = normed_scores.sum(axis=0)
    # Multiply by count
    fused = summed * nonzero_count

    sorted_docs: List[Tuple[int, float]] = sorted(
        [(int(i), float(fused[i])) for i in range(n_docs)],
        key=lambda x: x[1],
        reverse=True,
    )
    return sorted_docs


# ---------------------------------------------------------------------------
# ParallelHybridRepresentation
# ---------------------------------------------------------------------------


class ParallelHybridRepresentation(BaseRepresentation):
    """Parallel hybrid retrieval combining multiple models with fusion.

    Parameters
    ----------
    name : str, default="parallel_hybrid"
        A human-readable name.
    models : List[BaseRepresentation], optional
        List of retrieval models.  Defaults to
        ``[TfidfRepresentation(), BM25Representation(),
        EmbeddingRepresentation(encoder="word2vec")]``.
    fusion_method : str, default="rrf"
        Fusion strategy: one of ``"rrf"``, ``"combsum"``, ``"combmnz"``.
    rrf_k : int, default=60
        RRF constant (only used when ``fusion_method="rrf"``).
    weights : List[float], optional
        Optional per-model weights for weighted fusion.
        If ``None``, all models are equally weighted.
    """

    VALID_FUSION_METHODS = frozenset({"rrf", "combsum", "combmnz"})

    def __init__(
        self,
        name: str = "parallel_hybrid",
        models: Optional[List[BaseRepresentation]] = None,
        fusion_method: str = "rrf",
        rrf_k: int = 60,
        weights: Optional[List[float]] = None,
    ) -> None:
        super().__init__(name=name)
        if models is None:
            models = [
                TfidfRepresentation(),
                BM25Representation(),
                EmbeddingRepresentation(encoder="word2vec"),
            ]
        self._models: List[BaseRepresentation] = list(models)
        self._fusion_method = fusion_method
        self._rrf_k = rrf_k
        self._weights = weights

    # ---- fusion method property ----

    @property
    def fusion_method(self) -> str:
        """Fusion strategy (``"rrf"``, ``"combsum"``, or ``"combmnz"``)."""
        return self._fusion_method

    @fusion_method.setter
    def fusion_method(self, value: str) -> None:
        if value not in self.VALID_FUSION_METHODS:
            raise ValueError(
                f"Unknown fusion method '{value}'. "
                f"Must be one of {sorted(self.VALID_FUSION_METHODS)}."
            )
        self._fusion_method = value

    # ---- model management ----

    def add_model(self, model: BaseRepresentation) -> None:
        """Add a retrieval model to the ensemble.

        Parameters
        ----------
        model : BaseRepresentation
            A representation model instance.
        """
        self._models.append(model)

    # ---- BaseRepresentation interface ----

    def fit(self, docs: List[str]) -> "ParallelHybridRepresentation":
        """Fit all models on the same corpus.

        Parameters
        ----------
        docs : List[str]
            The corpus of raw text documents.

        Returns
        -------
        ParallelHybridRepresentation
            The fitted instance.

        Raises
        ------
        ValueError
            If *docs* is empty or no models are configured.
        """
        if len(docs) == 0:
            raise ValueError(
                "Empty corpus: cannot fit ParallelHybridRepresentation."
            )
        if len(self._models) == 0:
            raise ValueError(
                "No models configured in ParallelHybridRepresentation."
            )
        self._corpus_docs = docs
        self._n_docs = len(docs)

        for model in self._models:
            model.fit(docs)

        # Store doc representations needed for query-doc scoring
        self._doc_representations: Dict[int, Any] = {}
        for i, model in enumerate(self._models):
            if isinstance(model, TfidfRepresentation):
                self._doc_representations[i] = model.transform(docs)
            elif isinstance(model, EmbeddingRepresentation):
                self._doc_representations[i] = model._doc_embeddings
            # BM25 stores corpus internally; no extra storage needed

        self._is_fitted = True
        return self

    def transform(self, docs: List[str]) -> np.ndarray:
        """Not supported for parallel hybrid retrieval.

        Raises
        ------
        NotImplementedError
            Always, because this is a retrieval pipeline, not a
            vectorizer.
        """
        raise NotImplementedError(
            "ParallelHybridRepresentation is a retrieval pipeline and "
            "does not support transform(). Use retrieve() instead."
        )

    def _get_tfidf_scores(
        self,
        model: TfidfRepresentation,
        query: str,
        model_idx: int,
    ) -> np.ndarray:
        """Compute cosine similarity between a TF-IDF query vector and
        all corpus document vectors.

        Document vectors are obtained from the model's
        ``_cached_doc_vectors`` attribute (if set by the service layer
        at startup), or else lazily computed as a sparse CSR matrix.
        """
        query_vec = model.transform([query])[0]
        query_norm = query_vec / (np.linalg.norm(query_vec) + 1e-10)

        if model_idx not in self._doc_representations:
            # Use the service-level cache if available
            cached = getattr(model, "_cached_doc_vectors", None)
            if cached is not None:
                self._doc_representations[model_idx] = cached
            else:
                # Fall back to lazy compute from corpus texts
                if not hasattr(self, "_corpus_docs") or not self._corpus_docs:
                    raise RuntimeError(
                        "TF-IDF scoring requires corpus document texts "
                        "(set _corpus_docs on this instance)."
                    )
                self._doc_representations[model_idx] = model.transform(
                    self._corpus_docs,
                    sparse_output=True,
                )

        doc_vecs = self._doc_representations[model_idx]

        if issparse(doc_vecs):
            # doc_vecs is a CSR matrix — compute cosine similarity
            # without converting to dense.
            dot_products: np.ndarray = doc_vecs.dot(query_norm)          # (n_docs,)
            doc_sq_norms: np.ndarray = np.sqrt(
                doc_vecs.multiply(doc_vecs).sum(axis=1)
            ).A1                                                          # (n_docs,)
            doc_norms = np.maximum(doc_sq_norms, 1e-10)
            return dot_products / doc_norms
        else:
            # Dense doc matrix (small corpus path)
            d_norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
            d_normed = doc_vecs / (d_norms + 1e-10)
            return d_normed @ query_norm

    def _get_query_scores(
        self, model: BaseRepresentation, query: str, model_idx: int
    ) -> np.ndarray:
        """Compute a 1D score array (length = n_docs) for a query
        using the given model.

        Parameters
        ----------
        model : BaseRepresentation
            A fitted representation model.
        query : str
            Raw text query.
        model_idx : int
            Index of the model in ``self._models`` (used to look up
            cached doc representations).

        Returns
        -------
        np.ndarray
            Score array of shape ``(n_docs,)``, one score per corpus
            document.
        """
        # TF-IDF: cosine similarity between query vector and doc vectors
        if isinstance(model, TfidfRepresentation):
            return self._get_tfidf_scores(model, query, model_idx)

        # BM25: use get_scores
        if isinstance(model, BM25Representation):
            query_tokens = model._tokenizer(query)
            return model.get_scores(query_tokens)

        # Embedding: use get_similarity
        if isinstance(model, EmbeddingRepresentation):
            query_emb = model._encoder.encode([query])[0]
            return model.get_similarity(query_emb)

        # Fallback: try transform and hope it returns n_docs-length scores
        scores = model.transform([query])[0]
        if len(scores) == self._n_docs:
            return scores
        raise ValueError(
            f"Cannot compute per-document scores for model "
            f"{type(model).__name__} at index {model_idx}. "
            f"transform() returned {len(scores)} values but "
            f"corpus has {self._n_docs} documents."
        )

    def retrieve(
        self, query: str, k: int = 10
    ) -> List[Tuple[int, float]]:
        """Retrieve documents by fusing all model outputs.

        Parameters
        ----------
        query : str
            Raw text query.
        k : int, default=10
            Number of results to return.

        Returns
        -------
        List[Tuple[int, float]]
            List of ``(doc_index, score)`` tuples sorted by score
            descending.
        """
        if not self._is_fitted:
            raise ValueError(
                "ParallelHybridRepresentation is not fitted yet. "
                "Call fit() first."
            )
        if not self._models:
            raise ValueError(
                "No models configured in ParallelHybridRepresentation."
            )

        # Collect per-document scores from each model
        all_scores: List[np.ndarray] = []
        for i, model in enumerate(self._models):
            scores = self._get_query_scores(model, query, i)
            all_scores.append(scores)

        # Apply fusion
        if self._fusion_method == "rrf":
            # Convert scores to rankings
            rankings = []
            for scores in all_scores:
                ranking = list(np.argsort(scores)[::-1])
                rankings.append(ranking)
            fused = rrf_fusion(rankings, k=self._rrf_k)
        elif self._fusion_method == "combsum":
            fused = combsum_fusion(all_scores)
        elif self._fusion_method == "combmnz":
            fused = combmnz_fusion(all_scores)
        else:
            raise ValueError(
                f"Unknown fusion method '{self._fusion_method}'."
            )

        # Apply optional weights
        if self._weights is not None:
            # Weighted fusion only applies to combsum/combmnz style
            # For RRF, weights would need to be incorporated differently
            if self._fusion_method != "rrf":
                fused = self._apply_weights(all_scores)

        return fused[:k]

    def _apply_weights(
        self, score_lists: List[np.ndarray]
    ) -> List[Tuple[int, float]]:
        """Apply per-model weights to fused scores (internal helper).

        This is only used for combSUM/combMNZ style fusion with
        weights.
        """
        if len(self._weights) != len(score_lists):
            raise ValueError(
                f"Number of weights ({len(self._weights)}) must match "
                f"number of models ({len(score_lists)})."
            )
        n_docs = len(score_lists[0])
        fused = np.zeros(n_docs, dtype=np.float64)
        for scores, weight in zip(score_lists, self._weights):
            fused += weight * _minmax_normalize(scores)
        sorted_docs: List[Tuple[int, float]] = sorted(
            [(int(i), float(fused[i])) for i in range(n_docs)],
            key=lambda x: x[1],
            reverse=True,
        )
        return sorted_docs
