"""Candidate-set generation strategies.

Provides abstract base :class:`CandidateSetStrategy` and two concrete
implementations:

* :class:`UnionCandidateStrategy` — recall-oriented (documents
  containing **any** query term).
* :class:`IntersectionCandidateStrategy` — precision-oriented
  (documents containing **all** query terms).
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import List

from ..indexing.inverted_index import InvertedIndex
from ..indexing.boolean_retrieval import BooleanRetrieval


class CandidateSetStrategy(ABC):
    """Abstract base for candidate-set generation."""

    @abstractmethod
    def get_candidates(
        self, index: InvertedIndex, terms: List[str]
    ) -> List[int]:
        """Return candidate document IDs for the given query terms.

        Parameters
        ----------
        index : InvertedIndex
            The fitted inverted index.
        terms : list of str
            The preprocessed query terms.

        Returns
        -------
        list of int
            Sorted list of internal document IDs that form the
            candidate set.
        """


class UnionCandidateStrategy(CandidateSetStrategy):
    """Union of all doc IDs containing **any** query term.

    Recall-oriented — retrieves the broadest possible set of
    candidates.
    """

    def get_candidates(
        self, index: InvertedIndex, terms: List[str]
    ) -> List[int]:
        if not terms:
            return []

        result: List[int] = []
        for term in terms:
            if term not in index:
                continue
            plist = index.get_postings(term)
            if not result:
                result = plist
            else:
                result = BooleanRetrieval._union(result, plist)
        return result


class IntersectionCandidateStrategy(CandidateSetStrategy):
    """Intersection of doc IDs containing **all** query terms.

    Precision-oriented — only documents that contain every term are
    retained.
    """

    def get_candidates(
        self, index: InvertedIndex, terms: List[str]
    ) -> List[int]:
        if not terms:
            return []

        result: List[int] | None = None
        for term in terms:
            if term not in index:
                return []
            plist = index.get_postings(term)
            if result is None:
                result = plist
            else:
                result = BooleanRetrieval._intersect(result, plist)
        return result if result is not None else []
