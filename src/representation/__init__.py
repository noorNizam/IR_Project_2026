"""Document representation module.

Provides multiple document representation strategies:
- TF-IDF (scikit-learn based)
- BM25 (Okapi BM25)
- Dense embeddings (Sentence-Transformers / Word2Vec)
- Serial hybrid (two-stage retrieval)
- Parallel hybrid (multi-model fusion)
"""

from .base import BaseRepresentation
from .bm25 import BM25Representation
from .embedding import EmbeddingRepresentation
from .parallel_hybrid import (
    ParallelHybridRepresentation,
    combmnz_fusion,
    combsum_fusion,
    rrf_fusion,
)
from .serial_hybrid import SerialHybridRepresentation
from .tfidf import TfidfRepresentation

__all__ = [
    "BaseRepresentation",
    "TfidfRepresentation",
    "BM25Representation",
    "EmbeddingRepresentation",
    "SerialHybridRepresentation",
    "ParallelHybridRepresentation",
    "rrf_fusion",
    "combsum_fusion",
    "combmnz_fusion",
]
