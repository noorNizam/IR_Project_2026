"""Inverted-index module for the IR system.

Provides data structures and algorithms for building, compressing,
serialising, and querying inverted indices:

- :class:`InvertedIndex` — two-pass construction of an inverted index
- :class:`PositionalIndex` — index with word positions per document
- :class:`DocIdMapping` — mapping between external string doc IDs and
  internal sequential integer IDs
- :class:`BooleanRetrieval` — boolean query parser and executor
- Compression codecs: :class:`VariableByteCodec`,
  :class:`GammaCodec`, :class:`DeltaCodec`
"""

from .postings import DocIdMapping, Posting, PostingList
from .inverted_index import InvertedIndex
from .compression import (
    CompressionCodec,
    VariableByteCodec,
    GammaCodec,
    DeltaCodec,
    gaps_from_postings,
    postings_from_gaps,
)
from .serialization import save_index, load_index
from .boolean_retrieval import BooleanRetrieval
from .positional_index import PositionalIndex

__all__ = [
    "DocIdMapping",
    "Posting",
    "PostingList",
    "InvertedIndex",
    "CompressionCodec",
    "VariableByteCodec",
    "GammaCodec",
    "DeltaCodec",
    "gaps_from_postings",
    "postings_from_gaps",
    "save_index",
    "load_index",
    "BooleanRetrieval",
    "PositionalIndex",
]
