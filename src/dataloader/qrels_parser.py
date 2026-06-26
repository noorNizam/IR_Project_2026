"""Parser for the argsme_touche2022 qrels file.

The qrels file has a non-standard format:
    query_id \\t "doc1,doc2,..." \\t score1 \\t score2 \\t score3 \\t score4

Doc IDs contain suffixes like ``__PREMISE__41`` or ``__CONC__1`` that
must be stripped to obtain the base document ID.
"""

import re
from typing import List, Tuple

# ---------------------------------------------------------------------------
# Pattern to strip the ``__PREMISE__N`` / ``__CONC__N`` suffix
# ---------------------------------------------------------------------------
_SUFFIX_PATTERN: re.Pattern = re.compile(r"__[A-Z]+_\d+\Z")


class QrelsParser:
    """Static parser for argsme_touche2022 qrels.

    All methods are ``@staticmethod`` so the class serves as a simple
    namespace.
    """

    @staticmethod
    def parse_line(line: str) -> List[Tuple[str, str, List[int]]]:
        """Parse one line of the qrels file.

        Parameters
        ----------
        line : str
            A single line from ``qrels.tsv`` (without trailing newline).

        Returns
        -------
        List[Tuple[str, str, List[int]]]
            List of ``(query_id, raw_doc_id, [score1, score2, score3, score4])``
            tuples.  Multiple tuples are returned when a line references
            multiple (comma-separated) document IDs.

        Raises
        ------
        ValueError
            If the line cannot be parsed.
        """
        line = line.strip()
        if not line:
            return []

        parts = line.split("\t")
        if len(parts) < 6:
            raise ValueError(
                f"Expected at least 6 tab-separated fields, got {len(parts)}: {line!r}"
            )

        query_id = parts[0]
        doc_ids_str = parts[1]
        scores: List[int] = []
        for s in parts[2:6]:
            try:
                scores.append(int(s))
            except ValueError as exc:
                raise ValueError(
                    f"Invalid score value {s!r} in line: {line!r}"
                ) from exc

        # Split comma-separated doc IDs
        doc_ids = [did.strip() for did in doc_ids_str.split(",") if did.strip()]

        results: List[Tuple[str, str, List[int]]] = []
        for did in doc_ids:
            results.append((query_id, did, scores))
        return results

    @staticmethod
    def map_to_doc_id(raw_doc_id: str) -> str:
        """Strip the ``__PREMISE__N`` / ``__CONC__N`` suffix from a raw
        document ID.

        Parameters
        ----------
        raw_doc_id : str
            A raw document ID, e.g. ``"Sc065954f-Ae72bc9c6__PREMISE__41"``.

        Returns
        -------
        str
            The base document ID without suffix, e.g.
            ``"Sc065954f-Ae72bc9c6"``.  If no suffix is found, the
            original string is returned unchanged.
        """
        # Strip known suffix patterns
        result = _SUFFIX_PATTERN.sub("", raw_doc_id)
        # Also handle the case where the ID might have a single __
        # by splitting and taking the first part
        if "__" in result:
            result = result.split("__")[0]
        return result

    @staticmethod
    def consolidate_scores(scores: List[int], strategy: str = "mean") -> float:
        """Combine four relevance scores into a single label.

        Parameters
        ----------
        scores : List[int]
            List of exactly four integer scores (each in range 0-2).
        strategy : str, default="mean"
            Consolidation strategy:

            - ``"mean"`` — arithmetic mean of the four scores.
            - ``"max"`` — maximum score.
            - ``"any"`` — ``1.0`` if any score > 0, else ``0.0`` (binary).

        Returns
        -------
        float
            The consolidated relevance value.

        Raises
        ------
        ValueError
            If *scores* is empty or an unknown strategy is given.
        """
        if not scores:
            raise ValueError("Cannot consolidate empty score list.")

        if strategy == "mean":
            return sum(scores) / len(scores)
        if strategy == "max":
            return float(max(scores))
        if strategy == "any":
            return 1.0 if any(s > 0 for s in scores) else 0.0

        raise ValueError(
            f"Unknown consolidation strategy {strategy!r}. "
            f"Expected 'mean', 'max', or 'any'."
        )
