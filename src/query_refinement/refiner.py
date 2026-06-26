"""Pre-retrieval query refinement pipeline.

The :class:`QueryRefiner` orchestrates spelling correction, synonym
expansion, and autocomplete suggestions to produce a refined query
string.
"""

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from ..preprocessing.pipeline import PreprocessingPipeline
from ..query.processor import QueryProcessor

_BOOLEAN_RE = re.compile(r"\b(AND|OR|NOT)\b", re.IGNORECASE)


@dataclass
class RefinementResult:
    """Result of a query refinement operation.

    Parameters
    ----------
    original_query : str
        The raw query string as provided by the user.
    refined_query : str
        The refined query string after corrections and expansions.
    corrections : Dict[str, List[Tuple[str, int]]]
        Mapping from out-of-vocabulary term to list of ``(correction, distance)``.
    synonyms_added : Dict[str, List[str]]
        Mapping from original term to list of synonyms added.
    suggestions : List[Tuple[str, int]]
        Autocomplete suggestions based on the last query token.
    """

    original_query: str
    refined_query: str
    corrections: Dict[str, List[Tuple[str, int]]] = field(default_factory=dict)
    synonyms_added: Dict[str, List[str]] = field(default_factory=dict)
    suggestions: List[Tuple[str, int]] = field(default_factory=list)


class QueryRefiner:
    """Pre-retrieval query refinement pipeline.

    Parameters
    ----------
    corrector : Optional[SpellingCorrector], optional
        Spelling corrector instance.  If ``None``, correction is skipped.
    expander : Optional[SynonymsExpander], optional
        Synonym expander instance.  If ``None``, expansion is skipped.
    suggestor : Optional[QuerySuggestor], optional
        Query suggestor instance.  If ``None``, suggestions are skipped.
    pipeline : PreprocessingPipeline, optional
        The preprocessing pipeline used to tokenise queries.
        Defaults to :func:`~src.preprocessing.factory.nltk_pipeline`.
    """

    def __init__(
        self,
        corrector: object = None,
        expander: object = None,
        suggestor: object = None,
        pipeline: Optional[PreprocessingPipeline] = None,
    ) -> None:
        if pipeline is None:
            from ..preprocessing.factory import nltk_pipeline

            pipeline = nltk_pipeline()
        self._pipeline = pipeline
        self._corrector = corrector
        self._expander = expander
        self._suggestor = suggestor

    def _is_boolean(self, query: str) -> bool:
        """Check whether *query* looks like a boolean query.

        Parameters
        ----------
        query : str
            The raw query string.

        Returns
        -------
        bool
        """
        return bool(_BOOLEAN_RE.search(query))

    def _get_suggestions(self, query: str) -> List[Tuple[str, int]]:
        """Get autocomplete suggestions for the last token if applicable.

        Parameters
        ----------
        query : str
            The raw query string.

        Returns
        -------
        List[Tuple[str, int]]
        """
        if self._suggestor is None:
            return []
        if not query:
            return []
        if query[-1] == " ":
            return []
        tokens = query.split()
        if not tokens:
            return []
        return self._suggestor.suggest(tokens[-1])

    def refine(self, query: str) -> RefinementResult:
        """Run the full refinement pipeline on *query*.

        1. Tokenize the query.
        2. If boolean → return ``RefinementResult(original, original, {}, {}, [])``.
        3. For each token: correct OOV terms, expand in-vocabulary terms.
        4. Get suggestions if query ends with an incomplete word.
        5. Assemble: ``" ".join(corrected_tokens + all_synonyms)``.

        Parameters
        ----------
        query : str
            The raw query string.

        Returns
        -------
        RefinementResult
            A dataclass with the original query, refined query, corrections,
            synonyms, and suggestions.
        """
        if not query:
            return RefinementResult(
                original_query=query,
                refined_query=query,
            )

        if self._is_boolean(query):
            return RefinementResult(
                original_query=query,
                refined_query=query,
            )

        tokens = self._pipeline.process(query)
        if not tokens:
            return RefinementResult(
                original_query=query,
                refined_query=query,
            )

        corrections: Dict[str, List[Tuple[str, int]]] = {}
        synonyms_added: Dict[str, List[str]] = {}
        corrected_tokens: List[str] = []

        for token in tokens:
            corrected = token
            if self._corrector is not None:
                best, alts = self._corrector.correct(token)
                if alts:
                    corrections[token] = alts
                    corrected = best
            corrected_tokens.append(corrected)

            syns: List[str] = []
            if self._expander is not None:
                syns = self._expander.expand(corrected)
            if syns:
                synonyms_added[corrected] = syns

        all_synonyms = [
            s for syns in synonyms_added.values() for s in syns
        ]

        refined_tokens = corrected_tokens + all_synonyms
        refined_query = " ".join(refined_tokens)

        suggestions = self._get_suggestions(query)

        return RefinementResult(
            original_query=query,
            refined_query=refined_query,
            corrections=corrections,
            synonyms_added=synonyms_added,
            suggestions=suggestions,
        )

    def refine_and_search(
        self,
        query: str,
        query_processor: QueryProcessor,
        top_k: int = 10,
        scorer: str = "bm25",
        **scorer_kwargs: float,
    ) -> List[Tuple[int, float]]:
        """Convenience method: refine then search.

        Parameters
        ----------
        query : str
            The raw query string.
        query_processor : QueryProcessor
            Query processor to execute the search.
        top_k : int, optional
            Maximum number of results (default 10).
        scorer : str, optional
            Scorer name (default ``"bm25"``).
        **scorer_kwargs
            Additional keyword arguments for the scorer.

        Returns
        -------
        List[Tuple[int, float]]
            ``(doc_id, score)`` pairs.
        """
        result = self.refine(query)
        return query_processor.search(
            result.refined_query,
            top_k=top_k,
            scorer=scorer,
            **scorer_kwargs,
        )
