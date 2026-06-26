"""Positional index with word positions.

The :class:`PositionalIndex` stores, for each term, a mapping from
document ID to a list of positions (0-based offsets) where the term
appears in that document.  This enables phrase queries and proximity
search.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .postings import DocIdMapping, Posting, PostingList

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PositionalIndex
# ---------------------------------------------------------------------------

Positions = List[int]
"""Position list for a term in a document (sorted ascending)."""


class PositionalIndex:
    """Positional index over a document collection.

    Parameters
    ----------
    pipeline : callable, optional
        A callable that accepts a raw text string and returns a list
        of tokens.  If ``None``, a simple whitespace tokeniser with
        lowercasing is used.

    Attributes
    ----------
    vocabulary : list of str
        Sorted list of indexed terms.
    doc_id_mapping : DocIdMapping
        Mapping between external and internal document IDs.
    doc_count : int
        Number of indexed documents.
    """

    def __init__(
        self,
        pipeline: Optional[Callable[[str], List[str]]] = None,
    ) -> None:
        self._pipeline = pipeline or _default_tokeniser

        # Populated by fit()
        self._index: Dict[str, Dict[int, Positions]] = {}
        self._doc_id_mapping: Optional[DocIdMapping] = None
        self._doc_count: int = 0
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit(
        self,
        docs_iter: Union[
            Iterator[Tuple[str, str]],
            Callable[[], Iterator[Tuple[str, str]]],
        ],
        pipeline: Optional[Callable[[str], List[str]]] = None,
        doc_id_mapping: Optional[DocIdMapping] = None,
    ) -> None:
        """Build the positional index over *docs_iter*.

        Parameters
        ----------
        docs_iter : iterator or callable
            Yields (or returns an iterator over) ``(doc_id, text)``
            tuples.
        pipeline : callable, optional
            Preprocessing callable.  If ``None``, the pipeline
            provided at construction (or the default tokeniser) is
            used.
        doc_id_mapping : DocIdMapping, optional
            An existing mapping to reuse.  If ``None``, one is
            created on the fly.

        Raises
        ------
        ValueError
            If *docs_iter* yields no documents.
        """
        actual_pipeline = pipeline if pipeline is not None else self._pipeline

        if callable(docs_iter):
            docs_iter = docs_iter()

        index: Dict[str, Dict[int, Positions]] = {}
        mapping = doc_id_mapping if doc_id_mapping is not None else DocIdMapping()
        doc_count = 0

        for doc_id_str, text in docs_iter:
            internal_id = mapping.get_or_create(doc_id_str)
            tokens = actual_pipeline(text)
            doc_count += 1

            for pos, token in enumerate(tokens):
                if token not in index:
                    index[token] = {}
                doc_dict = index[token]
                if internal_id not in doc_dict:
                    doc_dict[internal_id] = []
                doc_dict[internal_id].append(pos)

        if doc_count == 0:
            raise ValueError("Empty corpus: no documents to index.")

        self._index = index
        self._doc_id_mapping = mapping
        self._doc_count = doc_count
        self._fitted = True

        logger.info(
            "PositionalIndex fitted: %d docs, %d terms",
            doc_count,
            len(index),
        )

    def get_positions(self, term: str, doc_id: int) -> Positions:
        """Return the sorted position list for *term* in *doc_id*.

        Parameters
        ----------
        term : str
            The term to look up.
        doc_id : int
            Internal document ID.

        Returns
        -------
        Positions
            Sorted list of positions (0-based).  Empty list if the
            term does not appear in the document.
        """
        if not self._fitted:
            raise ValueError("PositionalIndex is not fitted yet.")
        doc_dict = self._index.get(term, {})
        return list(doc_dict.get(doc_id, []))

    def get_postings(self, term: str) -> PostingList:
        """Return the list of document IDs containing *term*.

        Parameters
        ----------
        term : str
            The term to look up.

        Returns
        -------
        PostingList
            Sorted list of internal document IDs.
            Empty list if the term is not in the index.
        """
        if not self._fitted:
            raise ValueError("PositionalIndex is not fitted yet.")
        doc_dict = self._index.get(term, {})
        return sorted(doc_dict)

    @property
    def vocabulary(self) -> List[str]:
        """Return the list of indexed terms (sorted alphabetically)."""
        if not self._fitted:
            raise ValueError("PositionalIndex is not fitted yet.")
        return sorted(self._index)

    @property
    def doc_id_mapping(self) -> DocIdMapping:
        """Return the document-ID mapping used during fitting."""
        if not self._fitted or self._doc_id_mapping is None:
            raise ValueError("PositionalIndex is not fitted yet.")
        return self._doc_id_mapping

    @property
    def doc_count(self) -> int:
        """Return the number of indexed documents."""
        if not self._fitted:
            raise ValueError("PositionalIndex is not fitted yet.")
        return self._doc_count

    # ------------------------------------------------------------------
    # Container protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return the number of terms in the vocabulary."""
        if not self._fitted:
            raise ValueError("PositionalIndex is not fitted yet.")
        return len(self._index)

    def __contains__(self, term: object) -> bool:
        """Check whether *term* is in the index."""
        if not self._fitted:
            raise ValueError("PositionalIndex is not fitted yet.")
        return term in self._index

    def __repr__(self) -> str:
        fitted = "fitted" if self._fitted else "not fitted"
        if self._fitted:
            return (
                f"<PositionalIndex {fitted}: "
                f"{self._doc_count} docs, {len(self._index)} terms>"
            )
        return f"<PositionalIndex {fitted}>"


# ---------------------------------------------------------------------------
# Default tokeniser
# ---------------------------------------------------------------------------


def _default_tokeniser(text: str) -> List[str]:
    """Simple whitespace tokeniser with lowercasing."""
    return text.lower().split()
