"""Query expansion techniques for information retrieval.

Provides :class:`RocchioPRF`, :class:`Word2VecExpander`, and
:class:`CoOccurrenceExpander` for expanding user queries with
related terms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple, Union

import numpy as np

from ..indexing.inverted_index import InvertedIndex
from ..preprocessing.pipeline import PreprocessingPipeline


# ---------------------------------------------------------------------------
# ExpandedQuery
# ---------------------------------------------------------------------------


@dataclass
class ExpandedQuery:
    """Represents an expanded query with optional term weights.

    Parameters
    ----------
    terms : List[str]
        The expanded list of query terms.
    weights : Optional[List[float]], optional
        Corresponding weights for each term (aligned with *terms*).
    """

    terms: List[str]
    weights: Optional[List[float]] = None

    def to_query_string(self) -> str:
        """Return the expanded terms as a space-joined string.

        Returns
        -------
        str
            ``" ".join(self.terms)``.
        """
        return " ".join(self.terms)

    def to_query_tokens(self) -> List[str]:
        """Return the expanded terms as a list.

        Returns
        -------
        List[str]
            The *terms* list directly.
        """
        return self.terms

    def __len__(self) -> int:
        """Return the number of terms in the expanded query.

        Returns
        -------
        int
            ``len(self.terms)``.
        """
        return len(self.terms)


# ---------------------------------------------------------------------------
# RocchioPRF
# ---------------------------------------------------------------------------


class RocchioPRF:
    """Pseudo-relevance feedback using Rocchio's algorithm.

    Parameters
    ----------
    index : InvertedIndex
        The fitted inverted index (used for IDF and DF lookups).
    pipeline : PreprocessingPipeline
        The preprocessing pipeline for tokenising documents.
    alpha : float, default=1.0
        Weight for the original query vector.
    beta : float, default=0.75
        Weight for the relevant-document centroid.
    gamma : float, default=0.15
        Weight for the non-relevant-document centroid.
    top_k : int, default=10
        Number of top-ranked documents treated as relevant.
    bottom_k : int, default=30
        Number of documents immediately below *top_k* treated as
        non-relevant.
    top_n_terms : int, default=20
        Maximum number of expansion terms to add.
    min_df : int, default=2
        Minimum document frequency for a term to be considered.
    """

    def __init__(
        self,
        index: InvertedIndex,
        pipeline: PreprocessingPipeline,
        alpha: float = 1.0,
        beta: float = 0.75,
        gamma: float = 0.15,
        top_k: int = 10,
        bottom_k: int = 30,
        top_n_terms: int = 20,
        min_df: int = 2,
    ) -> None:
        self._index = index
        self._pipeline = pipeline
        self._alpha = alpha
        self._beta = beta
        self._gamma = gamma
        self._top_k = top_k
        self._bottom_k = bottom_k
        self._top_n_terms = top_n_terms
        self._min_df = min_df

    def expand(
        self,
        query: str,
        initial_results: List[Tuple[int, float]],
        doc_texts: List[str],
    ) -> ExpandedQuery:
        """Perform Rocchio relevance feedback expansion.

        Parameters
        ----------
        query : str
            The original raw query string.
        initial_results : List[Tuple[int, float]]
            ``(doc_id, score)`` pairs from an initial retrieval run,
            sorted by descending score.
        doc_texts : List[str]
            Raw text of each document, indexed by internal doc ID.

        Returns
        -------
        ExpandedQuery
            The original query terms plus expanded terms.
        """
        original_tokens = self._tokenize_and_dedup(query)

        if not initial_results:
            return ExpandedQuery(original_tokens)

        top_k = min(self._top_k, len(initial_results))
        bottom_k = min(self._bottom_k, max(0, len(initial_results) - top_k))

        relevant_ids = [doc_id for doc_id, _ in initial_results[:top_k]]
        non_relevant_ids = [
            doc_id for doc_id, _ in initial_results[top_k : top_k + bottom_k]
        ]

        mu_r = self._compute_centroid(relevant_ids, doc_texts)
        mu_n = self._compute_centroid(non_relevant_ids, doc_texts)

        all_terms: set[str] = set(mu_r.keys()) | set(mu_n.keys())
        q_new: Dict[str, float] = {}
        for term in all_terms:
            q_old = 1.0 if term in original_tokens else 0.0
            q_new[term] = (
                self._alpha * q_old
                + self._beta * mu_r.get(term, 0.0)
                - self._gamma * mu_n.get(term, 0.0)
            )

        filtered = [(t, v) for t, v in q_new.items() if v > 0]
        filtered.sort(key=lambda x: -x[1])
        top_terms = filtered[: self._top_n_terms]

        expanded_terms = [t for t, _ in top_terms if t not in original_tokens]

        return ExpandedQuery(original_tokens + expanded_terms)

    def _tokenize_and_dedup(self, text: str) -> List[str]:
        """Tokenise *text* with the pipeline and deduplicate.

        Parameters
        ----------
        text : str
            Raw text to tokenize.

        Returns
        -------
        List[str]
            Deduplicated tokens in order of first appearance.
        """
        tokens = self._pipeline.process(text)
        seen: set[str] = set()
        result: List[str] = []
        for t in tokens:
            if t not in seen:
                seen.add(t)
                result.append(t)
        return result

    def _compute_centroid(
        self,
        doc_ids: List[int],
        doc_texts: List[str],
    ) -> Dict[str, float]:
        """Compute the term centroid for a set of documents.

        Parameters
        ----------
        doc_ids : List[int]
            Internal document IDs.
        doc_texts : List[str]
            Raw text indexed by internal doc ID.

        Returns
        -------
        Dict[str, float]
            Mapping from term to centroid weight.
        """
        n_docs = len(doc_ids)
        if n_docs == 0:
            return {}

        N = self._index.doc_count
        centroid: Dict[str, float] = {}

        for doc_id in doc_ids:
            text = doc_texts[doc_id]
            tokens = self._pipeline.process(text)
            doc_len = len(tokens)
            if doc_len == 0:
                continue

            tf_local: Dict[str, int] = {}
            for token in tokens:
                tf_local[token] = tf_local.get(token, 0) + 1

            for term, tf in tf_local.items():
                if term not in self._index:
                    continue
                df = self._index.doc_frequency(term)
                if df < self._min_df:
                    continue
                idf = math.log((N - df + 0.5) / (df + 0.5))
                centroid[term] = centroid.get(term, 0.0) + idf * tf / doc_len

        if n_docs > 0:
            for term in centroid:
                centroid[term] /= n_docs

        return centroid


# ---------------------------------------------------------------------------
# Word2VecExpander
# ---------------------------------------------------------------------------


class Word2VecExpander:
    """Expand a query using Word2Vec word similarities.

    Parameters
    ----------
    w2v_model : Word2VecEncoder or KeyedVectors
        A fitted ``Word2VecEncoder`` (from ``src.representation.embedding``)
        or a gensim ``KeyedVectors`` instance.
    topn_per_term : int, default=5
        Maximum number of similar terms to retrieve per query term.
    min_similarity : float, default=0.5
        Minimum cosine similarity threshold for a term to be included.
    combine_strategy : str, default="union"
        How to combine expansions across query terms.  ``"union"``
        deduplicates with no weighting; ``"weighted"`` sums similarity
        scores for duplicates.
    """

    def __init__(
        self,
        w2v_model: object,
        topn_per_term: int = 5,
        min_similarity: float = 0.5,
        combine_strategy: str = "union",
    ) -> None:
        if combine_strategy not in ("union", "weighted"):
            raise ValueError(
                f"Unknown combine_strategy {combine_strategy!r}. "
                f"Expected 'union' or 'weighted'."
            )
        self._topn_per_term = topn_per_term
        self._min_similarity = min_similarity
        self._combine_strategy = combine_strategy

        # Extract KeyedVectors from Word2VecEncoder or accept directly
        from ..representation.embedding import Word2VecEncoder

        if isinstance(w2v_model, Word2VecEncoder):
            if w2v_model._model is None:
                raise ValueError(
                    "Word2VecEncoder has not been fitted. Call fit() first."
                )
            self._wv = w2v_model._model.wv
        else:
            # Assume it's a KeyedVectors instance
            from gensim.models.keyedvectors import KeyedVectors

            if not isinstance(w2v_model, KeyedVectors):
                raise TypeError(
                    f"Expected Word2VecEncoder or KeyedVectors, got {type(w2v_model)}"
                )
            self._wv = w2v_model

    def expand(self, query_tokens: List[str]) -> ExpandedQuery:
        """Expand *query_tokens* using Word2Vec similarity.

        Parameters
        ----------
        query_tokens : List[str]
            The tokenised query terms.

        Returns
        -------
        ExpandedQuery
            Original tokens plus expanded terms, with optional weights.
        """
        if not query_tokens:
            return ExpandedQuery([])

        if self._combine_strategy == "union":
            return self._expand_union(query_tokens)
        else:
            return self._expand_weighted(query_tokens)

    def _expand_union(self, query_tokens: List[str]) -> ExpandedQuery:
        """Expand using union strategy (deduplicate, no weights).

        Parameters
        ----------
        query_tokens : List[str]
            The tokenised query terms.

        Returns
        -------
        ExpandedQuery
        """
        expanded_terms: List[str] = []
        seen: set[str] = set()

        for token in query_tokens:
            if token not in self._wv:
                continue
            try:
                similar = self._wv.most_similar(token, topn=self._topn_per_term)
            except KeyError:
                continue
            for term, sim in similar:
                if sim >= self._min_similarity and term not in seen:
                    seen.add(term)
                    expanded_terms.append(term)

        return ExpandedQuery(query_tokens + expanded_terms)

    def _expand_weighted(self, query_tokens: List[str]) -> ExpandedQuery:
        """Expand using weighted strategy (sum similarity for duplicates).

        Parameters
        ----------
        query_tokens : List[str]
            The tokenised query terms.

        Returns
        -------
        ExpandedQuery
        """
        weight_map: Dict[str, float] = {}
        seen_original = set(query_tokens)

        for token in query_tokens:
            if token not in self._wv:
                continue
            try:
                similar = self._wv.most_similar(token, topn=self._topn_per_term)
            except KeyError:
                continue
            for term, sim in similar:
                if sim >= self._min_similarity and term not in seen_original:
                    weight_map[term] = weight_map.get(term, 0.0) + sim

        expanded_terms = list(weight_map.keys())
        weights = [weight_map[t] for t in expanded_terms]
        return ExpandedQuery(query_tokens + expanded_terms, weights=weights)


# ---------------------------------------------------------------------------
# CoOccurrenceExpander
# ---------------------------------------------------------------------------


class CoOccurrenceExpander:
    """Expand a query using term co-occurrence in the corpus.

    Parameters
    ----------
    index : InvertedIndex
        The fitted inverted index.
    pipeline : PreprocessingPipeline
        The preprocessing pipeline for tokenising documents.
    doc_texts : List[str]
        Raw text of each document, indexed by internal doc ID.
    top_n : int, default=10
        Number of co-occurring terms to return per query term.
    min_cooccurrence : int, default=2
        Minimum number of documents in which a term must co-occur.
    sample_size : int, default=50
        Maximum number of documents to sample from each posting list.
    """

    def __init__(
        self,
        index: InvertedIndex,
        pipeline: PreprocessingPipeline,
        doc_texts: List[str],
        top_n: int = 10,
        min_cooccurrence: int = 2,
        sample_size: int = 50,
    ) -> None:
        self._index = index
        self._pipeline = pipeline
        self._doc_texts = doc_texts
        self._top_n = top_n
        self._min_cooccurrence = min_cooccurrence
        self._sample_size = sample_size

    def expand(self, query_tokens: List[str]) -> ExpandedQuery:
        """Expand *query_tokens* using co-occurrence statistics.

        Parameters
        ----------
        query_tokens : List[str]
            The tokenised query terms.

        Returns
        -------
        ExpandedQuery
            Original tokens plus co-occurring terms.
        """
        if not query_tokens:
            return ExpandedQuery([])

        seen_set: set[str] = set()
        result_terms: List[str] = []

        for token in query_tokens:
            if token not in self._index:
                continue

            postings = self._index.get_postings(token)
            sampled = postings[: self._sample_size]

            cooc_count: Dict[str, int] = {}
            for doc_id in sampled:
                text = self._doc_texts[doc_id]
                tokens = self._pipeline.process(text)
                doc_terms = set(tokens)
                for t in doc_terms:
                    if t == token:
                        continue
                    cooc_count[t] = cooc_count.get(t, 0) + 1

            filtered = [
                (t, c) for t, c in cooc_count.items() if c >= self._min_cooccurrence
            ]
            filtered.sort(key=lambda x: -x[1])
            top_terms = filtered[: self._top_n]

            for term, _ in top_terms:
                if term not in seen_set and term not in query_tokens:
                    seen_set.add(term)
                    result_terms.append(term)

        return ExpandedQuery(query_tokens + result_terms)
