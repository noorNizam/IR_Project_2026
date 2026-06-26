"""Spelling correction using Levenshtein distance against index vocabulary.

The :class:`SpellingCorrector` builds a two-level index keyed by first
character and word length for efficient candidate pruning during edit
distance evaluation.
"""

from typing import Dict, List, Tuple

from ._util import compound_split, levenshtein


class SpellingCorrector:
    """Spelling correction using Levenshtein distance against index vocabulary.

    Builds a two-level index at init: ``{first_char: {length: [vocab_indices]}}``
    for efficient candidate pruning (≈95% reduction).

    Parameters
    ----------
    vocabulary : List[str]
        Sorted list of vocabulary terms.
    max_distance : int, default=2
        Maximum edit distance for a correction to be considered.
    top_n : int, default=3
        Maximum number of correction candidates to return.
    max_candidates : int, default=200
        Caps the number of candidates evaluated for short terms.
    """

    def __init__(
        self,
        vocabulary: List[str],
        max_distance: int = 2,
        top_n: int = 3,
        max_candidates: int = 200,
    ) -> None:
        self._vocabulary = list(vocabulary)
        self._vocab_set: set[str] = set(vocabulary)
        self._max_distance = max_distance
        self._top_n = top_n
        self._max_candidates = max_candidates

        self._char_len_index: Dict[str, Dict[int, List[int]]] = {}
        self._build_index()

    def _build_index(self) -> None:
        """Build the two-level ``{first_char: {length: [indices]}}`` index."""
        for idx, term in enumerate(self._vocabulary):
            if not term:
                continue
            first = term[0]
            length = len(term)
            self._char_len_index.setdefault(first, {}).setdefault(length, []).append(idx)

    def correct(self, term: str) -> Tuple[str, List[Tuple[str, int]]]:
        """Return ``(best_correction, [(alternative, dist), ...])``.

        If *term* is already in the vocabulary, returns ``(term, [])``.
        If no correction can be found, returns ``(term, [])``.

        Parameters
        ----------
        term : str
            The possibly misspelled term.

        Returns
        -------
        Tuple[str, List[Tuple[str, int]]]
            ``(best_correction, list of (alternative, distance))``.
        """
        if len(term) <= 2:
            return term, []

        lower = term.lower()
        if lower in self._vocab_set:
            return term, []

        candidates = self.find_candidates(lower)
        if not candidates:
            return term, []

        best_term, best_dist = candidates[0]
        if best_dist == 0:
            return term, []

        return best_term, candidates[: self._top_n]

    def find_candidates(self, term: str) -> List[Tuple[str, int]]:
        """Return all vocabulary terms within *max_distance* with distances.

        Pruning strategy:
        - Only terms whose length differs by at most *max_distance*.
        - Only terms that share the first character with *term*.
        - If the pruned candidate set exceeds *max_candidates*, the first
          *max_candidates* entries are used.

        Parameters
        ----------
        term : str
            The query term (lowercased).

        Returns
        -------
        List[Tuple[str, int]]
            ``(candidate, edit_distance)`` sorted by (distance, term) ascending.
        """
        if len(term) <= 2:
            return []

        first_char = term[0]
        term_len = len(term)
        max_dist = self._max_distance

        candidates: List[Tuple[str, int]] = []

        if first_char not in self._char_len_index:
            return []

        length_map = self._char_len_index[first_char]
        for length, indices in length_map.items():
            if abs(length - term_len) > max_dist:
                continue
            if len(candidates) >= self._max_candidates:
                break
            for idx in indices:
                if len(candidates) >= self._max_candidates:
                    break
                vocab_term = self._vocabulary[idx]
                dist = levenshtein(term, vocab_term)
                if dist <= max_dist:
                    candidates.append((vocab_term, dist))

        candidates.sort(key=lambda x: (x[1], x[0]))
        return candidates
