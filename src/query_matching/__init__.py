"""Query matching module: expansion, reranking, clustering, and the
query-matching pipeline.

Provides:
- :class:`ExpandedQuery` — a dataclass for holding expanded query terms
- :class:`RocchioPRF` — pseudo-relevance feedback via Rocchio's algorithm
- :class:`Word2VecExpander` — query expansion using Word2Vec similarities
- :class:`CoOccurrenceExpander` — query expansion using term co-occurrence
- :class:`Reranker` — abstract base class for rerankers
- :class:`EmbeddingReranker` — dense-embedding-based reranking
- :class:`RRFReranker` — Reciprocal Rank Fusion reranker
- :class:`QueryMatchingPipeline` — end-to-end pipeline combining expansion
  and reranking
- :class:`ClusterEngine` — K-Means document clustering
- :class:`TopicModelEngine` — LDA / NMF topic modeling
"""

from .expansion import ExpandedQuery, RocchioPRF, Word2VecExpander, CoOccurrenceExpander
from .reranking import Reranker, EmbeddingReranker, RRFReranker
from .pipeline import QueryMatchingPipeline
from .clustering import ClusterEngine, TopicModelEngine, ClusterSummary, TopicSummary

__all__ = [
    "ExpandedQuery",
    "RocchioPRF",
    "Word2VecExpander",
    "CoOccurrenceExpander",
    "Reranker",
    "EmbeddingReranker",
    "RRFReranker",
    "QueryMatchingPipeline",
    "ClusterEngine",
    "TopicModelEngine",
    "ClusterSummary",
    "TopicSummary",
]
