"""Inverted index with two-pass construction.

The :class:`InvertedIndex` class builds an inverted index over a
collection of documents using a configurable preprocessing pipeline.
The construction follows a two-pass map-reduce style:

1. **Pass 1**: tokenise every document, emit ``(term, doc_id)`` for
   each unique term per document, and collect per-document term
   frequencies.
2. **Pass 2**: sort the emitted pairs lexicographically and merge
   them into ``{term: PostingList}`` dictionaries.
"""

from __future__ import annotations

import logging
from typing import Callable, Dict, Iterator, List, Optional, Sequence, Tuple, Union

from .postings import DocIdMapping, Posting, PostingList

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Type alias for the document iterator
# ---------------------------------------------------------------------------

DocIter = Union[
    Iterator[Tuple[str, str]],
    Callable[[], Iterator[Tuple[str, str]]],
]
"""An iterator (or callable returning an iterator) yielding
``(doc_id: str, text: str)`` tuples."""

# ---------------------------------------------------------------------------
# InvertedIndex
# ---------------------------------------------------------------------------


class InvertedIndex:
    """Inverted index over a document collection.

    Parameters
    ----------
    pipeline : callable, optional
        A callable that accepts a raw text string and returns a list
        of tokens.  If ``None`` (default), a simple whitespace
        tokeniser with lowercasing is used internally.

    Attributes
    ----------
    doc_count : int
        Number of documents in the index.
    avgdl : float
        Average document length (in tokens) across the collection.
    term_doc_freq : dict of str → int
        Document frequency for each term (number of docs containing
        the term).
    term_frequencies : dict of str → dict of int → int
        Per-document term frequencies ``{term: {doc_id: count}}``.
    doc_id_mapping : DocIdMapping or None
        The mapping used during fitting.
    """

    def __init__(
        self,
        pipeline: Optional[Callable[[str], List[str]]] = None,
    ) -> None:
        self._pipeline = pipeline or _default_tokeniser

        # Populated by fit()
        self._postings: Dict[str, PostingList] = {}
        self._term_doc_freq: Dict[str, int] = {}
        self._term_frequencies: Dict[str, Dict[int, int]] = {}
        self._doc_id_mapping: Optional[DocIdMapping] = None

        self._doc_lengths: List[float] = []
        self._doc_count: int = 0
        self._avgdl: float = 0.0
        self._fitted: bool = False

    # ------------------------------------------------------------------
    # Public properties
    # ------------------------------------------------------------------

    @property
    def doc_count(self) -> int:
        """Return the number of indexed documents."""
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return self._doc_count

    @property
    def avgdl(self) -> float:
        """Return the average document length (in tokens)."""
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return self._avgdl

    @property
    def term_doc_freq(self) -> Dict[str, int]:
        """Return the document frequency dictionary.

        Maps each term to the number of documents containing it.
        """
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return dict(self._term_doc_freq)

    @property
    def term_frequencies(self) -> Dict[str, Dict[int, int]]:
        """Return the per-document term-frequency dictionary.

        ``{term: {doc_id: count}}`` — sparse, only includes documents
        that contain the term.
        """
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return {t: dict(tf) for t, tf in self._term_frequencies.items()}

    @property
    def doc_lengths(self) -> List[float]:
        """Return per-document lengths (in tokens)."""
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return list(self._doc_lengths)

    @property
    def doc_id_mapping(self) -> DocIdMapping:
        """Return the document-ID mapping used during fitting."""
        if not self._fitted or self._doc_id_mapping is None:
            raise ValueError("InvertedIndex is not fitted yet.")
        return self._doc_id_mapping

    @property
    def vocabulary(self) -> List[str]:
        """Return the list of indexed terms (sorted alphabetically)."""
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return sorted(self._postings)

    # ------------------------------------------------------------------
    # Fitting (two-pass construction)
    # ------------------------------------------------------------------

    def fit(
        self,
        docs_iter: DocIter,
        pipeline: Optional[Callable[[str], List[str]]] = None,
        doc_id_mapping: Optional[DocIdMapping] = None,
    ) -> None:
        """Build the inverted index over *docs_iter*.

        Parameters
        ----------
        docs_iter : iterator or callable
            Yields (or returns an iterator over) ``(doc_id, text)``
            tuples.
        pipeline : callable, optional
            Preprocessing callable.  If ``None``, the pipeline provided
            at construction (or the default tokeniser) is used.
        doc_id_mapping : DocIdMapping, optional
            An existing mapping to reuse.  If ``None``, one is created
            on the fly as documents are encountered.

        Raises
        ------
        ValueError
            If *docs_iter* yields no documents.
        """
        actual_pipeline = pipeline if pipeline is not None else self._pipeline

        # Allow both callable and iterable
        if callable(docs_iter):
            docs_iter = docs_iter()

        # ---- Pass 1: tokenise, emit pairs, collect TFs ----
        pairs: List[Tuple[str, int]] = []
        mapping = doc_id_mapping if doc_id_mapping is not None else DocIdMapping()
        total_tokens = 0
        doc_count = 0
        doc_lengths: List[float] = []
        term_frequencies: Dict[str, Dict[int, int]] = {}

        for doc_id_str, text in docs_iter:
            internal_id = mapping.get_or_create(doc_id_str)
            tokens = actual_pipeline(text)
            doc_length = len(tokens)
            doc_lengths.append(float(doc_length))
            total_tokens += doc_length
            doc_count += 1

            # Unique terms for posting, all terms for TF
            seen: set[str] = set()
            tf_local: Dict[str, int] = {}
            for token in tokens:
                tf_local[token] = tf_local.get(token, 0) + 1
                if token not in seen:
                    pairs.append((token, internal_id))
                    seen.add(token)

            # Merge local TF into global TF dict
            for term, count in tf_local.items():
                if term not in term_frequencies:
                    term_frequencies[term] = {}
                term_frequencies[term][internal_id] = count

        if doc_count == 0:
            raise ValueError("Empty corpus: no documents to index.")

        self._doc_count = doc_count
        self._doc_lengths = doc_lengths
        self._avgdl = total_tokens / doc_count
        self._doc_id_mapping = mapping
        self._term_frequencies = term_frequencies

        # ---- Pass 2: sort and merge ----
        pairs.sort(key=lambda x: (x[0], x[1]))

        postings: Dict[str, PostingList] = {}
        term_doc_freq: Dict[str, int] = {}

        i = 0
        n = len(pairs)
        while i < n:
            term = pairs[i][0]
            plist: PostingList = []
            while i < n and pairs[i][0] == term:
                plist.append(pairs[i][1])
                i += 1
            plist.sort()
            postings[term] = plist
            term_doc_freq[term] = len(plist)

        self._postings = postings
        self._term_doc_freq = term_doc_freq
        self._fitted = True

        logger.info(
            "InvertedIndex fitted: %d docs, %d terms, avgdl=%.2f",
            doc_count,
            len(postings),
            self._avgdl,
        )

    # ------------------------------------------------------------------
    # Access methods
    # ------------------------------------------------------------------

    def get_postings(self, term: str) -> PostingList:
        """Return the posting list for *term*.

        Parameters
        ----------
        term : str
            The query term.

        Returns
        -------
        PostingList
            Sorted list of internal document IDs.
            Empty list if the term is not in the index.
        """
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return list(self._postings.get(term, []))

    def doc_frequency(self, term: str) -> int:
        """Return the document frequency of *term*.

        Parameters
        ----------
        term : str
            The query term.

        Returns
        -------
        int
            Number of documents containing *term*.
            Zero if the term is not in the index.
        """
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return self._term_doc_freq.get(term, 0)

    def term_frequency(self, term: str, doc_id: int) -> int:
        """Return the term frequency of *term* in *doc_id*.

        Parameters
        ----------
        term : str
            The query term.
        doc_id : int
            Internal document ID.

        Returns
        -------
        int
            The number of times *term* appears in *doc_id*.
            Zero if not found.
        """
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        doc_tfs = self._term_frequencies.get(term, {})
        return doc_tfs.get(doc_id, 0)

    # ------------------------------------------------------------------
    # Container protocol
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        """Return the number of terms in the vocabulary."""
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return len(self._postings)

    def __contains__(self, term: object) -> bool:
        """Check whether *term* is in the index."""
        if not self._fitted:
            raise ValueError("InvertedIndex is not fitted yet.")
        return term in self._postings

    def __getitem__(self, term: str) -> PostingList:
        """Return the posting list for *term* (alias for :meth:`get_postings`)."""
        return self.get_postings(term)

    def __repr__(self) -> str:
        fitted = "fitted" if self._fitted else "not fitted"
        if self._fitted:
            return (
                f"<InvertedIndex {fitted}: "
                f"{self._doc_count} docs, {len(self._postings)} terms, "
                f"avgdl={self._avgdl:.2f}>"
            )
        return f"<InvertedIndex {fitted}>"


# ---------------------------------------------------------------------------
# Default tokeniser (fallback when no pipeline is provided)
# ---------------------------------------------------------------------------


def _default_tokeniser(text: str) -> List[str]:
    """Simple whitespace tokeniser with lowercasing."""
    return text.lower().split()
