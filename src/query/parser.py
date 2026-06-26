"""Query string parsing and tokenisation.

The :class:`QueryParser` wraps a :class:`PreprocessingPipeline` to
convert a raw query string into a list of normalised tokens, with
deduplication and stopword filtering.
"""

from __future__ import annotations

import re
from typing import List

from ..preprocessing.pipeline import PreprocessingPipeline

_BOOLEAN_PATTERN = re.compile(r"\b(AND|OR|NOT)\b", re.IGNORECASE)
_BOOLEAN_SPLIT_PATTERN = re.compile(r"(\b(?:AND|OR|NOT)\b|[()])", re.IGNORECASE)


class QueryParser:
    """Tokenise and analyse query strings.

    Parameters
    ----------
    pipeline : PreprocessingPipeline
        The preprocessing pipeline used to tokenise the query.
    """

    def __init__(self, pipeline: PreprocessingPipeline) -> None:
        self._pipeline = pipeline

    def parse(self, query: str) -> List[str]:
        """Tokenize the query, deduplicate tokens preserving first-occurrence order.

        Parameters
        ----------
        query : str
            The raw query string.

        Returns
        -------
        List[str]
            A list of unique tokens in order of first appearance.
            Empty list if the query is empty or contains only stopwords.
        """
        tokens = self._pipeline.process(query)
        if not tokens:
            return []

        seen: set[str] = set()
        deduped: List[str] = []
        for token in tokens:
            if token not in seen:
                seen.add(token)
                deduped.append(token)
        return deduped

    def has_boolean_operators(self, query: str) -> bool:
        """Check whether *query* contains boolean operators (AND, OR, NOT).

        The check is case-insensitive and uses word-boundary matching.

        Parameters
        ----------
        query : str
            The raw query string.

        Returns
        -------
        bool
            ``True`` if any of AND, OR, NOT appear as standalone words.
        """
        return bool(_BOOLEAN_PATTERN.search(query))

    def parse_boolean(self, query: str) -> str:
        """Return the query string unchanged for boolean retrieval.

        Parameters
        ----------
        query : str
            The raw query string.

        Returns
        -------
        str
            The query as-is (tokenisation is handled by
            :class:`~src.indexing.boolean_retrieval.BooleanRetrieval`).
        """
        return query

    def parse_boolean_preprocessed(self, query: str) -> str:
        """Parse a boolean query, applying the preprocessing pipeline to
        search terms while preserving boolean operators and parentheses.

        Parameters
        ----------
        query : str
            Raw boolean query string (e.g. ``"running AND (cats OR dogs)"``).

        Returns
        -------
        str
            Preprocessed boolean query with stemmed tokens
            (e.g. ``"run AND (cat OR dog)"``).
        """
        parts = _BOOLEAN_SPLIT_PATTERN.split(query)
        processed_parts: List[str] = []
        for part in parts:
            part_stripped = part.strip()
            if not part_stripped:
                continue
            upper = part_stripped.upper()
            if upper in ("AND", "OR", "NOT") or part_stripped in ("(", ")"):
                processed_parts.append(upper if upper in ("AND", "OR", "NOT") else part_stripped)
            else:
                tokens = self._pipeline.process(part_stripped)
                if len(tokens) > 1:
                    processed_parts.append(" AND ".join(tokens))
                elif len(tokens) == 1:
                    processed_parts.append(tokens[0])
                else:
                    processed_parts.append(part_stripped)
        return " ".join(processed_parts)
