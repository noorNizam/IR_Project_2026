"""Query processing module for the IR system.

Provides query parsing, candidate set generation, scoring, and the
top-level :class:`QueryProcessor` that ties everything together.
"""

from .parser import QueryParser
from .candidate_set import (
    CandidateSetStrategy,
    UnionCandidateStrategy,
    IntersectionCandidateStrategy,
)
from .scorer import BM25Scorer, TfidfScorer
from .processor import QueryProcessor

__all__ = [
    "QueryParser",
    "CandidateSetStrategy",
    "UnionCandidateStrategy",
    "IntersectionCandidateStrategy",
    "BM25Scorer",
    "TfidfScorer",
    "QueryProcessor",
]
