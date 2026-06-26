"""BM25 document representation using the ``rank_bm25`` library."""

import logging
import warnings
from copy import deepcopy
from typing import Callable, List, Optional, Tuple

import numpy as np

from src.preprocessing import nltk_pipeline
from .base import BaseRepresentation

logger = logging.getLogger(__name__)


class BM25Representation(BaseRepresentation):
    """BM25 document representation wrapping
    :class:`rank_bm25.BM25Okapi`.

    Parameters
    ----------
    name : str, default="bm25"
        A human-readable name for this representation.
    k1 : float, default=1.5
        BM25 parameter controlling term-frequency saturation.
    b : float, default=0.75
        BM25 parameter controlling document-length normalisation.
    epsilon : float, default=0.25
        BM25 parameter to avoid negative scores.
    tokenizer : Callable[[str], List[str]], optional
        A callable that takes a raw text string and returns a list of
        tokens.  Defaults to ``nltk_pipeline().process``, which
        applies full IR preprocessing (lowercase, NLTK tokenization,
        stopword removal, Porter stemming).

    Attributes
    ----------
    _corpus_tokens : List[List[str]]
        Tokenised versions of the corpus documents.
    _bm25 : BM25Okapi, optional
        The underlying BM25 model.  Rebuilt lazily when ``k1`` or
        ``b`` changes.
    _params_changed : bool
        Flag indicating that ``k1`` or ``b`` has changed since the
        last BM25 rebuild.
    """

    def __init__(
        self,
        name: str = "bm25",
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
        tokenizer: Optional[Callable[[str], List[str]]] = None,
    ) -> None:
        super().__init__(name=name)
        if tokenizer is None:
            tokenizer = nltk_pipeline().process
        self._tokenizer = tokenizer
        self._k1 = k1
        self._b = b
        self._epsilon = epsilon
        self._corpus_tokens: List[List[str]] = []
        self._bm25: Optional["BM25Okapi"] = None  # type: ignore[name-defined]
        self._params_changed: bool = False

    # ---- k1 property with dirty flag ----

    @property
    def k1(self) -> float:
        """BM25 term-frequency saturation parameter."""
        return self._k1

    @k1.setter
    def k1(self, value: float) -> None:
        if value < 0:
            raise ValueError(f"k1 must be non-negative, got {value}")
        if value != self._k1:
            self._k1 = value
            self._params_changed = True

    @property
    def b(self) -> float:
        """BM25 document-length normalisation parameter."""
        return self._b

    @b.setter
    def b(self, value: float) -> None:
        if not (0.0 <= value <= 1.0):
            raise ValueError(f"b must be in [0, 1], got {value}")
        if value != self._b:
            self._b = value
            self._params_changed = True

    # ---- internal helpers ----

    def _ensure_bm25(self) -> None:
        """Rebuild the underlying ``BM25Okapi`` instance if parameters
        have changed since the last build.
        """
        if self._bm25 is None or self._params_changed:
            from rank_bm25 import BM25Okapi

            self._bm25 = BM25Okapi(
                self._corpus_tokens,
                k1=self._k1,
                b=self._b,
                epsilon=self._epsilon,
            )
            self._params_changed = False

    # ---- BaseRepresentation interface ----

    def fit(self, docs: List[str]) -> "BM25Representation":
        """Fit the BM25 model on *docs*.

        Parameters
        ----------
        docs : List[str]
            The corpus of raw text documents.

        Returns
        -------
        BM25Representation
            The fitted instance.

        Raises
        ------
        ValueError
            If *docs* is empty.
        """
        if len(docs) == 0:
            raise ValueError("Empty corpus: cannot fit BM25Representation.")
        self._corpus_tokens = [self._tokenizer(doc) for doc in docs]
        self._params_changed = True
        self._ensure_bm25()
        self._is_fitted = True
        return self

    def transform(self, docs: List[str]) -> np.ndarray:
        """Return BM25 scores of *docs* (as queries) against the fitted
        corpus.

        Each document in *docs* is treated as a query and its BM25 score
        against every corpus document is computed.

        Parameters
        ----------
        docs : List[str]
            Query documents to score.

        Returns
        -------
        np.ndarray
            Score matrix of shape ``(len(docs), n_corpus_docs)`` where
            element ``[i, j]`` is the BM25 score of the *i*-th query
            document against the *j*-th corpus document.
        """
        self._check_fitted()
        self._ensure_bm25()
        scores = []
        for doc in docs:
            tokens = self._tokenizer(doc)
            scores.append(self._bm25.get_scores(tokens))  # type: ignore[union-attr]
        return np.array(scores)

    # ---- BM25-specific methods ----

    def get_scores(self, query_tokens: List[str]) -> np.ndarray:
        """Return BM25 scores for a single tokenised query.

        Parameters
        ----------
        query_tokens : List[str]
            Tokenised query.

        Returns
        -------
        np.ndarray
            Array of BM25 scores, one per corpus document.
        """
        self._check_fitted()
        self._ensure_bm25()
        return np.array(self._bm25.get_scores(query_tokens))  # type: ignore[union-attr]

    def get_top_n(
        self, query_tokens: List[str], n: int = 10
    ) -> List[Tuple[int, float]]:
        """Return the top-*n* most relevant document indices with scores.

        Parameters
        ----------
        query_tokens : List[str]
            Tokenised query.
        n : int, default=10
            Number of results to return.

        Returns
        -------
        List[Tuple[int, float]]
            List of ``(doc_index, score)`` tuples, sorted by score
            descending.
        """
        self._check_fitted()
        self._ensure_bm25()
        scores: np.ndarray = np.array(
            self._bm25.get_scores(query_tokens)  # type: ignore[union-attr]
        )
        top_indices = np.argsort(scores)[::-1][:n]
        return [(int(idx), float(scores[idx])) for idx in top_indices]
