"""Autocomplete suggestions from index vocabulary via binary search.

The :class:`QuerySuggestor` uses standard-library bisection over the
sorted vocabulary to find all terms matching a given prefix.
"""

from bisect import bisect_left, bisect_right
from typing import Dict, List, Optional, Tuple


class QuerySuggestor:
    """Autocomplete suggestions from index vocabulary via binary search.

    Parameters
    ----------
    vocabulary : List[str]
        Sorted list of all vocabulary terms.
    term_doc_freq : Optional[Dict[str, int]], optional
        Document frequency for ranking suggestions (descending ``df``).
        If ``None``, lexical order is used.
    top_k : int, default=10
        Maximum number of suggestions to return.
    """

    def __init__(
        self,
        vocabulary: List[str],
        term_doc_freq: Optional[Dict[str, int]] = None,
        top_k: int = 10,
    ) -> None:
        self._vocabulary = list(vocabulary)
        self._term_doc_freq = term_doc_freq
        self._top_k = top_k

    def suggest(self, prefix: str) -> List[Tuple[str, int]]:
        """Return ``(suggestion, doc_frequency)`` pairs sorted by ``df`` descending.

        Empty prefix returns an empty list.

        Parameters
        ----------
        prefix : str
            The prefix string to autocomplete.

        Returns
        -------
        List[Tuple[str, int]]
            Up to *top_k* ``(term, doc_frequency)`` pairs.
        """
        if not prefix:
            return []

        start = bisect_left(self._vocabulary, prefix)
        end = bisect_right(self._vocabulary, prefix + chr(0x10FFFF))

        matching = self._vocabulary[start:end]
        if not matching:
            return []

        if self._term_doc_freq is not None:
            matching.sort(
                key=lambda t: self._term_doc_freq.get(t, 0),
                reverse=True,
            )
        else:
            matching.sort()

        top = matching[: self._top_k]
        if self._term_doc_freq is not None:
            return [(t, self._term_doc_freq.get(t, 0)) for t in top]
        return [(t, 0) for t in top]
