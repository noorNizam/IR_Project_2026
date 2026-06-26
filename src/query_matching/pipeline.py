"""End-to-end query-matching pipeline.

Combines query expansion and reranking into a single search workflow
via :class:`QueryMatchingPipeline`.
"""

from __future__ import annotations

from typing import List, Optional, Tuple

from ..query.processor import QueryProcessor
from .expansion import (
    CoOccurrenceExpander,
    ExpandedQuery,
    RocchioPRF,
    Word2VecExpander,
)
from .reranking import Reranker


class QueryMatchingPipeline:
    """End-to-end pipeline combining expansion and reranking.

    Parameters
    ----------
    query_processor : QueryProcessor
        The underlying ``QueryProcessor`` used for initial retrieval.
    expander : optional
        An expander instance (``RocchioPRF``, ``Word2VecExpander``,
        ``CoOccurrenceExpander``) or ``None``.
    reranker : Reranker, optional
        A ``Reranker`` instance or ``None``.
    initial_top_k : int, default=100
        Number of results to retrieve from the initial search before
        expansion / reranking.
    doc_texts : List[str], optional
        Raw document texts indexed by internal doc ID.  Required when
        *expander* is ``RocchioPRF`` or ``CoOccurrenceExpander``.

    Raises
    ------
    ValueError
        If *expander* is ``RocchioPRF`` or ``CoOccurrenceExpander`` and
        *doc_texts* is ``None``.
    """

    def __init__(
        self,
        query_processor: QueryProcessor,
        expander: object = None,
        reranker: Optional[Reranker] = None,
        initial_top_k: int = 100,
        doc_texts: Optional[List[str]] = None,
    ) -> None:
        if isinstance(expander, (RocchioPRF, CoOccurrenceExpander)) and doc_texts is None:
            raise ValueError(
                "doc_texts is required when expander is RocchioPRF or "
                "CoOccurrenceExpander."
            )
        self._query_processor = query_processor
        self._expander = expander
        self._reranker = reranker
        self._initial_top_k = initial_top_k
        self._doc_texts = doc_texts

    def search(
        self,
        query: str,
        top_k: int = 10,
        scorer: str = "bm25",
        **scorer_kwargs: float,
    ) -> List[Tuple[int, float]]:
        """Run a search through the pipeline.

        Boolean queries (containing AND, OR, NOT) bypass expansion and
        reranking and are routed directly to
        :class:`~src.query.processor.QueryProcessor`.

        Parameters
        ----------
        query : str
            The raw query string.
        top_k : int, default=10
            Maximum number of results to return.
        scorer : str, default="bm25"
            Scoring method forwarded to ``QueryProcessor``.
        **scorer_kwargs
            Additional keyword arguments forwarded to the scorer
            constructor (e.g. ``k1=1.2``, ``b=0.8``).

        Returns
        -------
        List[Tuple[int, float]]
            ``(doc_id, score)`` pairs for the top-*k* results.
        """
        # Boolean queries bypass expansion and reranking
        if self._query_processor.parser.has_boolean_operators(query):
            return self._query_processor.search(
                query, top_k=top_k, scorer=scorer, **scorer_kwargs
            )

        # --- Expansion stage ---
        if isinstance(self._expander, RocchioPRF):
            initial = self._query_processor.search(
                query, top_k=self._initial_top_k, scorer=scorer, **scorer_kwargs
            )
            if initial:
                expanded = self._expander.expand(
                    query, initial, self._doc_texts  # type: ignore[arg-type]
                )
                results = self._query_processor.search(
                    expanded.to_query_string(),
                    top_k=self._initial_top_k,
                    scorer=scorer,
                    **scorer_kwargs,
                )
            else:
                results = initial

        elif isinstance(self._expander, (Word2VecExpander, CoOccurrenceExpander)):
            tokens = self._query_processor.parser.parse(query)
            expanded = self._expander.expand(tokens)
            results = self._query_processor.search(
                expanded.to_query_string(),
                top_k=self._initial_top_k,
                scorer=scorer,
                **scorer_kwargs,
            )

        else:
            # No expander
            results = self._query_processor.search(
                query, top_k=self._initial_top_k, scorer=scorer, **scorer_kwargs
            )

        # --- Reranking stage ---
        if self._reranker is not None and results:
            results = self._reranker.rerank(query, results, top_k=top_k)
        else:
            results = results[:top_k]

        return results
