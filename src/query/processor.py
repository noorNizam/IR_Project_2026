"""Top-level query processor.

The :class:`QueryProcessor` ties together parsing, candidate-set
generation, and scoring to provide a unified ``search()`` interface.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

from ..indexing.inverted_index import InvertedIndex
from ..indexing.boolean_retrieval import BooleanRetrieval
from ..preprocessing.pipeline import PreprocessingPipeline
from .parser import QueryParser
from .candidate_set import CandidateSetStrategy, UnionCandidateStrategy
from .scorer import BM25Scorer, TfidfScorer


class QueryProcessor:
    """High-level entry point for ranked and boolean retrieval.

    Parameters
    ----------
    index : InvertedIndex
        The fitted inverted index to search against.
    pipeline : PreprocessingPipeline
        The preprocessing pipeline for tokenising queries.
    """

    def __init__(
        self,
        index: InvertedIndex,
        pipeline: PreprocessingPipeline,
    ) -> None:
        self.parser = QueryParser(pipeline)
        self.candidate_strategy: CandidateSetStrategy = UnionCandidateStrategy()
        self.scorer: Optional[BM25Scorer] = None
        self._index = index
        self._boolean_retrieval = BooleanRetrieval(index)

    def search(
        self,
        query: str,
        top_k: int = 10,
        scorer: str = "bm25",
        **scorer_kwargs: float,
    ) -> List[Tuple[int, float]]:
        """Run a search query and return the top-*k* results.

        If the query contains boolean operators (AND, OR, NOT), it is
        routed to :class:`~src.indexing.boolean_retrieval.BooleanRetrieval`.
        Otherwise the standard ranked-retrieval pipeline is used:
        tokenisation, candidate-set generation, and scoring.

        Parameters
        ----------
        query : str
            The raw query string.
        top_k : int, optional
            Maximum number of results to return (default 10).
        scorer : str, optional
            Scoring method: ``"bm25"`` or ``"tfidf"`` (default ``"bm25"``).
        **scorer_kwargs
            Additional keyword arguments forwarded to the scorer
            constructor (e.g. ``k1=1.2``, ``b=0.8``, ``smooth_idf=False``).

        Returns
        -------
        list of (int, float)
            ``(doc_id, score)`` pairs for the top-*k* results, sorted
            by descending score.
        """
        if self.parser.has_boolean_operators(query):
            boolean_query = self.parser.parse_boolean_preprocessed(query)
            result_ids = self._boolean_retrieval.evaluate(boolean_query)
            return [(doc_id, 1.0) for doc_id in result_ids[:top_k]]

        terms = self.parser.parse(query)
        if not terms:
            return []

        candidates = self.candidate_strategy.get_candidates(self._index, terms)
        if not candidates:
            return []

        if scorer == "bm25":
            self.scorer = BM25Scorer(self._index, **scorer_kwargs)
        elif scorer == "tfidf":
            self.scorer = TfidfScorer(self._index, **scorer_kwargs)
        else:
            raise ValueError(f"Unknown scorer: {scorer!r}. Expected 'bm25' or 'tfidf'.")

        scored = self.scorer.score_batch(terms, candidates)
        return scored[:top_k]

    def search_batch(
        self,
        queries: List[str],
        top_k: int = 10,
        scorer: str = "bm25",
        **scorer_kwargs: float,
    ) -> Dict[str, List[Tuple[int, float]]]:
        """Process multiple queries and return a mapping of results.

        Parameters
        ----------
        queries : list of str
            The raw query strings.
        top_k : int, optional
            Maximum number of results per query (default 10).
        scorer : str, optional
            Scoring method: ``"bm25"`` or ``"tfidf"`` (default ``"bm25"``).
        **scorer_kwargs
            Additional keyword arguments forwarded to the scorer
            constructor.

        Returns
        -------
        dict of str → list of (int, float)
            Maps each query string to its top-*k* results.
        """
        return {
            q: self.search(q, top_k=top_k, scorer=scorer, **scorer_kwargs)
            for q in queries
        }
