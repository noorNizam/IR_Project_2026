"""Boolean retrieval query parser and executor.

The :class:`BooleanRetrieval` class supports queries with the
operators ``AND``, ``OR``, and ``NOT`` (case-insensitive), as well
as parenthesised sub-expressions.

Grammar ::

    expression   → term ( "OR" term )*
    term         → factor ( "AND" factor )*
    factor       → "(" expression ")"
                 | "NOT" factor
                 | WORD

Examples:

- ``cat AND mat``
- ``cat OR dog``
- ``cat AND NOT dog``
- ``(cat OR dog) AND yard``
"""

from __future__ import annotations

import logging
import re
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Set, Tuple, Union

from .inverted_index import InvertedIndex
from .postings import Posting, PostingList

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Tokenizer
# ---------------------------------------------------------------------------

_TOKEN_PATTERN = re.compile(r"[()]|[^\s()]+")


def _tokenize(query: str) -> Iterator[str]:
    """Yield tokens from *query*.

    Tokens are either parentheses or whitespace-delimited words.
    All tokens are lowercased.
    """
    for match in _TOKEN_PATTERN.finditer(query):
        yield match.group(0).lower()


# ---------------------------------------------------------------------------
# BooleanRetrieval
# ---------------------------------------------------------------------------


class BooleanRetrieval:
    """Boolean query evaluator over an inverted index.

    Parameters
    ----------
    index : InvertedIndex
        The fitted inverted index to query against.
    """

    def __init__(self, index: InvertedIndex) -> None:
        self._index = index

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def evaluate(self, query_str: str) -> PostingList:
        """Evaluate a boolean query and return matching doc IDs.

        Parameters
        ----------
        query_str : str
            Boolean query string (e.g. ``"cat AND mat"``).

        Returns
        -------
        PostingList
            Sorted list of internal document IDs that satisfy the
            query.  Empty list if no documents match.
        """
        tokens = list(_tokenize(query_str))
        if not tokens:
            return []
        parser = _QueryParser(tokens, self._index)
        result = parser.parse_expression()
        return result

    # ------------------------------------------------------------------
    # Set operations (two-pointer merge)
    # ------------------------------------------------------------------

    @staticmethod
    def _intersect(list1: PostingList, list2: PostingList) -> PostingList:
        """Return the intersection of two sorted posting lists.

        Two-pointer merge in O(n + m) time.

        Parameters
        ----------
        list1 : PostingList
            First sorted posting list.
        list2 : PostingList
            Second sorted posting list.

        Returns
        -------
        PostingList
            Sorted intersection.
        """
        result: PostingList = []
        i = j = 0
        while i < len(list1) and j < len(list2):
            if list1[i] == list2[j]:
                result.append(list1[i])
                i += 1
                j += 1
            elif list1[i] < list2[j]:
                i += 1
            else:
                j += 1
        return result

    @staticmethod
    def _union(list1: PostingList, list2: PostingList) -> PostingList:
        """Return the union of two sorted posting lists.

        Merge-style union in O(n + m) time.

        Parameters
        ----------
        list1 : PostingList
            First sorted posting list.
        list2 : PostingList
            Second sorted posting list.

        Returns
        -------
        PostingList
            Sorted union.
        """
        result: PostingList = []
        i = j = 0
        while i < len(list1) and j < len(list2):
            if list1[i] == list2[j]:
                result.append(list1[i])
                i += 1
                j += 1
            elif list1[i] < list2[j]:
                result.append(list1[i])
                i += 1
            else:
                result.append(list2[j])
                j += 1
        # Append remaining
        if i < len(list1):
            result.extend(list1[i:])
        if j < len(list2):
            result.extend(list2[j:])
        return result

    @staticmethod
    def _difference(list1: PostingList, list2: PostingList) -> PostingList:
        """Return all doc IDs in *list1* that are not in *list2*.

        Two-pointer difference in O(n + m) time.

        Parameters
        ----------
        list1 : PostingList
            The "positive" sorted posting list.
        list2 : PostingList
            The "negative" sorted posting list.

        Returns
        -------
        PostingList
            Sorted list of elements in *list1* but not in *list2*.
        """
        result: PostingList = []
        i = j = 0
        while i < len(list1):
            if j >= len(list2):
                result.append(list1[i])
                i += 1
            elif list1[i] < list2[j]:
                result.append(list1[i])
                i += 1
            elif list1[i] == list2[j]:
                i += 1
                j += 1
            else:
                j += 1
        return result


# ---------------------------------------------------------------------------
# Internal recursive-descent parser
# ---------------------------------------------------------------------------

class _QueryParser:
    """Recursive-descent parser for boolean queries.

    Grammar ::

        expression   → term ( "OR" term )*
        term         → factor ( "AND" factor )*
                       | factor ( "AND NOT" factor )*
        factor       → "(" expression ")"
                       | "NOT" factor
                       | WORD
    """

    def __init__(self, tokens: List[str], index: InvertedIndex) -> None:
        self._tokens = tokens
        self._pos = 0
        self._index = index

    # ------------------------------------------------------------------
    # Token helpers
    # ------------------------------------------------------------------

    def _peek(self) -> Optional[str]:
        """Return the current token without consuming it."""
        if self._pos < len(self._tokens):
            return self._tokens[self._pos]
        return None

    def _advance(self) -> str:
        """Consume and return the current token."""
        token = self._tokens[self._pos]
        self._pos += 1
        return token

    def _expect(self, expected: str) -> None:
        """Consume the current token, asserting it equals *expected*."""
        token = self._advance()
        if token != expected:
            raise ValueError(
                f"Expected {expected!r}, got {token!r} "
                f"at position {self._pos}"
            )

    # ------------------------------------------------------------------
    # Grammar rules
    # ------------------------------------------------------------------

    def parse_expression(self) -> PostingList:
        """Parse an ``expression`` (lowest precedence = OR).

        expression → term ( "OR" term )*
        """
        result = self._parse_term()
        while self._peek() == "or":
            self._advance()  # consume "or"
            right = self._parse_term()
            result = BooleanRetrieval._union(result, right)
        return result

    def _parse_term(self) -> PostingList:
        """Parse a ``term`` (medium precedence = AND / AND NOT).

        term → factor ( "AND" factor )*
             | factor ( "AND NOT" factor )*
        """
        result = self._parse_factor()
        while self._peek() == "and":
            self._advance()  # consume "and"
            # Check for "NOT"
            if self._peek() == "not":
                self._advance()  # consume "not"
                right = self._parse_factor()
                result = BooleanRetrieval._difference(result, right)
            else:
                right = self._parse_factor()
                result = BooleanRetrieval._intersect(result, right)
        return result

    def _parse_factor(self) -> PostingList:
        """Parse a ``factor`` (highest precedence).

        factor → "(" expression ")"
               | "NOT" factor
               | WORD
        """
        token = self._peek()

        if token is None:
            raise ValueError("Unexpected end of query")

        if token == "not":
            self._advance()  # consume "not"
            inner = self._parse_factor()
            # NOT of a term: all docs except those in inner
            all_docs = self._get_all_doc_ids()
            return BooleanRetrieval._difference(all_docs, inner)

        if token == "(":
            self._advance()  # consume "("
            result = self.parse_expression()
            self._expect(")")
            return result

        # It's a WORD (term)
        term = self._advance()
        return self._index.get_postings(term)

    def _get_all_doc_ids(self) -> PostingList:
        """Return a sorted list of all document IDs in the index.

        This is needed for the ``NOT`` operation.
        """
        # Build from the vocabulary — get all posting lists, union them
        all_ids: Set[int] = set()
        for term in self._index.vocabulary:
            all_ids.update(self._index.get_postings(term))
        return sorted(all_ids)
