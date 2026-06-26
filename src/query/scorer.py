"""Scoring functions for ranked retrieval.

Provides :class:`BM25Scorer` and :class:`TfidfScorer` that compute
per-document relevance scores given a list of query terms and a set
of candidate document IDs.
"""

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from ..indexing.inverted_index import InvertedIndex


class BM25Scorer:
    """BM25 scorer (Robertson–Walker formula).

    Parameters
    ----------
    index : InvertedIndex
        The fitted inverted index.
    k1 : float, default=1.5
        Term-frequency saturation parameter.
    b : float, default=0.75
        Length-normalisation parameter.
    epsilon : float, default=0.25
        Floor value for IDF to avoid negative scores.
    """

    def __init__(
        self,
        index: InvertedIndex,
        k1: float = 1.5,
        b: float = 0.75,
        epsilon: float = 0.25,
    ) -> None:
        self._index = index
        self._k1 = k1
        self._b = b
        self._epsilon = epsilon
        self._N: int = index.doc_count
        self._avgdl: float = index.avgdl
        self._doc_lengths: List[float] = list(index.doc_lengths)

    def score(self, term: str, doc_id: int) -> float:
        """Compute the BM25 score for a single (term, doc_id) pair.

        Parameters
        ----------
        term : str
            The query term.
        doc_id : int
            Internal document ID.

        Returns
        -------
        float
            The BM25 contribution of *term* to *doc_id*.
            0.0 if the term or doc_id is not in the index.
        """
        if doc_id >= self._N:
            return 0.0
        if term not in self._index:
            return 0.0
        tf = self._index.term_frequency(term, doc_id)
        if tf == 0:
            return 0.0

        df = self._index.doc_frequency(term)
        idf = math.log((self._N - df + 0.5) / (df + 0.5))
        if self._epsilon is not None and idf < self._epsilon:
            idf = self._epsilon

        doc_len = self._doc_lengths[doc_id]
        denom = tf + self._k1 * (
            1.0 - self._b + self._b * doc_len / self._avgdl
        )
        if denom == 0.0:
            return 0.0
        return idf * (tf * (self._k1 + 1.0)) / denom

    def score_batch(
        self, terms: List[str], candidates: List[int]
    ) -> List[Tuple[int, float]]:
        """Score all *candidates* against *terms*, returning sorted results.

        Precomputes IDF values for all terms once, then scores each
        candidate document.  Results are filtered to exclude zero-score
        documents and returned in descending order.

        Parameters
        ----------
        terms : list of str
            The preprocessed query terms.
        candidates : list of int
            Candidate internal document IDs.

        Returns
        -------
        list of (int, float)
            ``(doc_id, score)`` pairs sorted by descending score.
        """
        if not candidates or not terms:
            return []

        idf_cache: Dict[str, float] = {}
        for term in terms:
            if term not in self._index:
                continue
            df = self._index.doc_frequency(term)
            idf = math.log((self._N - df + 0.5) / (df + 0.5))
            if self._epsilon is not None and idf < self._epsilon:
                idf = self._epsilon
            idf_cache[term] = idf

        if not idf_cache:
            return []

        results: List[Tuple[int, float]] = []
        for doc_id in candidates:
            if doc_id >= self._N:
                continue
            doc_len = self._doc_lengths[doc_id]
            total = 0.0
            for term in terms:
                if term not in idf_cache:
                    continue
                tf = self._index.term_frequency(term, doc_id)
                if tf == 0:
                    continue
                idf = idf_cache[term]
                denom = tf + self._k1 * (
                    1.0 - self._b + self._b * doc_len / self._avgdl
                )
                if denom != 0.0:
                    total += idf * (tf * (self._k1 + 1.0)) / denom
            if total > 0.0:
                results.append((doc_id, total))

        results.sort(key=lambda x: -x[1])
        return results


class TfidfScorer:
    """TF-IDF scorer with configurable smoothing and sublinear TF.

    Parameters
    ----------
    index : InvertedIndex
        The fitted inverted index.
    smooth_idf : bool, default=True
        Apply smoothed IDF: ``log((N + 1) / (df + 1)) + 1``.
        When ``False``, uses raw ``log(N / df)``.
    sublinear_tf : bool, default=True
        Apply sublinear TF scaling: ``1 + log(tf)`` when ``tf > 0``.
        When ``False``, uses raw ``tf``.
    """

    def __init__(
        self,
        index: InvertedIndex,
        smooth_idf: bool = True,
        sublinear_tf: bool = True,
    ) -> None:
        self._index = index
        self._smooth_idf = smooth_idf
        self._sublinear_tf = sublinear_tf
        self._N: int = index.doc_count

    def score(self, term: str, doc_id: int) -> float:
        """Compute the TF-IDF score for a single (term, doc_id) pair.

        Parameters
        ----------
        term : str
            The query term.
        doc_id : int
            Internal document ID.

        Returns
        -------
        float
            The TF-IDF contribution of *term* to *doc_id*.
            0.0 if the term or doc_id is not in the index.
        """
        if doc_id >= self._N:
            return 0.0
        if term not in self._index:
            return 0.0
        tf = self._index.term_frequency(term, doc_id)
        if tf == 0:
            return 0.0

        df = self._index.doc_frequency(term)
        if self._smooth_idf:
            idf = math.log((self._N + 1.0) / (df + 1.0))
        else:
            idf = math.log(self._N / df) if df > 0 else 0.0
        idf += 1.0

        if self._sublinear_tf:
            tf_weight = 1.0 + math.log(tf)
        else:
            tf_weight = float(tf)

        return tf_weight * idf

    def score_batch(
        self, terms: List[str], candidates: List[int]
    ) -> List[Tuple[int, float]]:
        """Score all *candidates* against *terms*, returning sorted results.

        Precomputes IDF values for all terms once, then scores each
        candidate document.  Results are filtered to exclude zero-score
        documents and returned in descending order.

        Parameters
        ----------
        terms : list of str
            The preprocessed query terms.
        candidates : list of int
            Candidate internal document IDs.

        Returns
        -------
        list of (int, float)
            ``(doc_id, score)`` pairs sorted by descending score.
        """
        if not candidates or not terms:
            return []

        idf_cache: Dict[str, float] = {}
        for term in terms:
            if term not in self._index:
                continue
            df = self._index.doc_frequency(term)
            if self._smooth_idf:
                idf = math.log((self._N + 1.0) / (df + 1.0))
            else:
                idf = math.log(self._N / df) if df > 0 else 0.0
            idf += 1.0
            idf_cache[term] = idf

        if not idf_cache:
            return []

        results: List[Tuple[int, float]] = []
        for doc_id in candidates:
            if doc_id >= self._N:
                continue
            total = 0.0
            for term in terms:
                if term not in idf_cache:
                    continue
                tf = self._index.term_frequency(term, doc_id)
                if tf == 0:
                    continue
                idf = idf_cache[term]
                if self._sublinear_tf:
                    tf_weight = 1.0 + math.log(tf)
                else:
                    tf_weight = float(tf)
                total += tf_weight * idf
            if total > 0.0:
                results.append((doc_id, total))

        results.sort(key=lambda x: -x[1])
        return results
