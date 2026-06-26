"""Pure helper functions for query refinement.

Provides Levenshtein distance, vocabulary prefix range lookup,
and compound-split logic used by the corrector and suggestor.
"""

from bisect import bisect_left, bisect_right
from typing import List, Set, Tuple


def levenshtein(s1: str, s2: str) -> int:
    """Return Levenshtein edit distance between *s1* and *s2*.

    Uses a single-row DP array for O(min(n, m)) space.

    Parameters
    ----------
    s1 : str
        First string.
    s2 : str
        Second string.

    Returns
    -------
    int
        Edit distance (number of insertions, deletions, substitutions).
    """
    n, m = len(s1), len(s2)
    if n < m:
        s1, s2 = s2, s1
        n, m = m, n

    prev = list(range(m + 1))
    curr = [0] * (m + 1)

    for i in range(1, n + 1):
        curr[0] = i
        for j in range(1, m + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr[j] = min(
                prev[j] + 1,
                curr[j - 1] + 1,
                prev[j - 1] + cost,
            )
        prev, curr = curr, prev

    return prev[m]


def prefix_range(
    vocabulary: List[str],
    prefix: str,
) -> Tuple[int, int]:
    """Return (start, end) indices for all terms starting with *prefix*.

    Uses ``bisect_left`` / ``bisect_right`` from the standard library.
    The result is a half-open interval ``[start, end)``.

    Parameters
    ----------
    vocabulary : List[str]
        Sorted list of vocabulary terms.
    prefix : str
        The prefix to search for.

    Returns
    -------
    Tuple[int, int]
        ``(start, end)`` indices into *vocabulary*.  If no terms match,
        ``start == end``.
    """
    start = bisect_left(vocabulary, prefix)
    end = bisect_right(vocabulary, prefix + chr(0x10FFFF))
    return start, end


def compound_split(
    term: str,
    vocab_set: Set[str],
) -> List[Tuple[str, str]]:
    """Return all valid (left, right) splits where both halves are in *vocab_set*.

    Parameters
    ----------
    term : str
        The term to split (e.g. ``"catfood"``).
    vocab_set : Set[str]
        Set of known vocabulary terms.

    Returns
    -------
    List[Tuple[str, str]]
        List of ``(left, right)`` pairs for every valid split.
        Empty list if no valid compound split exists.
    """
    results: List[Tuple[str, str]] = []
    for i in range(1, len(term)):
        left = term[:i]
        right = term[i:]
        if left in vocab_set and right in vocab_set:
            results.append((left, right))
    return results
