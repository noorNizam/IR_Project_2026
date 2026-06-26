"""Tests for the query module (R4 — Query Processing)."""

import math
from typing import Callable, List, Optional, Tuple

import pytest
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import TfidfVectorizer

from src.indexing import InvertedIndex
from src.preprocessing import PreprocessingPipeline, nltk_pipeline
from src.query import (
    BM25Scorer,
    IntersectionCandidateStrategy,
    QueryParser,
    QueryProcessor,
    TfidfScorer,
    UnionCandidateStrategy,
)

# ---------------------------------------------------------------------------
# Test corpora
# ---------------------------------------------------------------------------

SHORT_CORPUS = [
    "the cat sat on the mat",
    "the dog played in the yard",
    "cats and dogs are pets",
    "the mat was dirty",
    "birds flew over the yard",
]

CORPUS_FOR_SCORING = [
    "the cat in the hat",
    "the dog and the cat",
    "cat cat cat",
    "dog dog dog dog",
    "the bird flew",
]


# ---------------------------------------------------------------------------
# Helper: build an InvertedIndex from a corpus list
# ---------------------------------------------------------------------------


def _build_index(
    corpus: List[str],
    doc_ids: Optional[List[str]] = None,
    pipeline: Optional[Callable[[str], List[str]]] = None,
) -> InvertedIndex:
    """Build and return an InvertedIndex from a list of texts."""
    if doc_ids is None:
        doc_ids = [f"doc{i}" for i in range(len(corpus))]
    docs_iter: List[Tuple[str, str]] = list(zip(doc_ids, corpus))
    actual_pipeline = pipeline.process if hasattr(pipeline, "process") else pipeline
    index = InvertedIndex(pipeline=actual_pipeline)
    index.fit(iter(docs_iter))
    return index


# ===================================================================
# TestQueryParser
# ===================================================================


class TestQueryParser:
    """Tests for QueryParser."""

    @pytest.fixture
    def parser(self) -> QueryParser:
        return QueryParser(nltk_pipeline())

    def test_simple_query(self, parser: QueryParser) -> None:
        """Basic tokenisation and dedup."""
        tokens = parser.parse("cat sat mat")
        assert tokens == ["cat", "sat", "mat"]

    def test_dedup_preserves_order(self, parser: QueryParser) -> None:
        """Duplicate tokens are removed, first occurrence order kept."""
        tokens = parser.parse("cat cat mat cat mat")
        assert tokens == ["cat", "mat"]

    def test_empty_query(self, parser: QueryParser) -> None:
        """Empty string returns empty list."""
        assert parser.parse("") == []

    def test_whitespace_only(self, parser: QueryParser) -> None:
        """Whitespace-only query returns empty list."""
        assert parser.parse("   ") == []

    def test_boolean_detection_and(self, parser: QueryParser) -> None:
        """Detect AND operator."""
        assert parser.has_boolean_operators("cat AND dog") is True

    def test_boolean_detection_or(self, parser: QueryParser) -> None:
        """Detect OR operator."""
        assert parser.has_boolean_operators("cat OR dog") is True

    def test_boolean_detection_not(self, parser: QueryParser) -> None:
        """Detect NOT operator."""
        assert parser.has_boolean_operators("NOT cat") is True

    def test_boolean_detection_case_insensitive(self, parser: QueryParser) -> None:
        """Boolean operators are detected case-insensitively."""
        assert parser.has_boolean_operators("cat and dog") is True
        assert parser.has_boolean_operators("cat And dog") is True

    def test_no_boolean_detection(self, parser: QueryParser) -> None:
        """Plain query without operators returns False."""
        assert parser.has_boolean_operators("cat sat mat") is False

    def test_boolean_operator_inside_word(self, parser: QueryParser) -> None:
        """AND inside a word (e.g. 'thousand') does NOT trigger boolean detection."""
        assert parser.has_boolean_operators("thousand") is False
        assert parser.has_boolean_operators("thunder") is False

    def test_parse_boolean_passthrough(self, parser: QueryParser) -> None:
        """parse_boolean returns query unchanged."""
        assert parser.parse_boolean("cat AND dog") == "cat AND dog"

    def test_all_stopwords_returns_empty(self) -> None:
        """Query consisting only of stopwords returns empty list."""
        parser = QueryParser(nltk_pipeline())
        tokens = parser.parse("the a an in of")
        assert tokens == []


# ===================================================================
# TestCandidateSetStrategy
# ===================================================================


class TestCandidateSetStrategy:
    """Tests for candidate-set generation strategies."""

    @pytest.fixture
    def index(self) -> InvertedIndex:
        return _build_index(SHORT_CORPUS, pipeline=nltk_pipeline())

    def test_union_single_term(self, index: InvertedIndex) -> None:
        """Union with a single term returns its postings list."""
        strategy = UnionCandidateStrategy()
        candidates = strategy.get_candidates(index, ["cat"])
        assert candidates == [0]

    def test_union_multiple_terms(self, index: InvertedIndex) -> None:
        """Union returns docs containing any query term."""
        strategy = UnionCandidateStrategy()
        candidates = strategy.get_candidates(index, ["cat", "dog"])
        # cat: doc0, dog: doc1
        assert 0 in candidates
        assert 1 in candidates
        assert len(candidates) == 2

    def test_union_empty_terms(self, index: InvertedIndex) -> None:
        """Empty terms list returns empty list."""
        strategy = UnionCandidateStrategy()
        assert strategy.get_candidates(index, []) == []

    def test_union_oov_skipped(self, index: InvertedIndex) -> None:
        """OOV terms are silently skipped."""
        strategy = UnionCandidateStrategy()
        candidates = strategy.get_candidates(index, ["xyznonexistent", "cat"])
        assert candidates == [0]

    def test_union_all_oov(self, index: InvertedIndex) -> None:
        """All OOV terms return empty list."""
        strategy = UnionCandidateStrategy()
        assert strategy.get_candidates(index, ["xyz1", "xyz2"]) == []

    def test_intersection_single_term(self, index: InvertedIndex) -> None:
        """Intersection with a single term returns its postings list."""
        strategy = IntersectionCandidateStrategy()
        candidates = strategy.get_candidates(index, ["cat"])
        assert candidates == [0]

    def test_intersection_multiple_terms(self, index: InvertedIndex) -> None:
        """Intersection returns only docs containing all terms."""
        strategy = IntersectionCandidateStrategy()
        # "the" is in docs 0,1,3,4 with bm25 pipeline; "mat" in docs 0,3
        candidates = strategy.get_candidates(index, ["the", "mat"])
        assert sorted(candidates) == [0, 3]

    def test_intersection_empty_terms(self, index: InvertedIndex) -> None:
        """Empty terms list returns empty list."""
        strategy = IntersectionCandidateStrategy()
        assert strategy.get_candidates(index, []) == []

    def test_intersection_oov_returns_empty(self, index: InvertedIndex) -> None:
        """Any OOV term causes intersection to return empty."""
        strategy = IntersectionCandidateStrategy()
        candidates = strategy.get_candidates(index, ["xyznonexistent", "cat"])
        assert candidates == []

    def test_intersection_no_common(self, index: InvertedIndex) -> None:
        """Terms with no common docs return empty list."""
        strategy = IntersectionCandidateStrategy()
        # "cat" only in doc0, "dog" only in doc1
        candidates = strategy.get_candidates(index, ["cat", "dog"])
        assert candidates == []


# ===================================================================
# TestBM25Scorer
# ===================================================================


class TestBM25Scorer:
    """Tests for BM25Scorer, cross-validated against rank_bm25."""

    @pytest.fixture
    def index(self) -> InvertedIndex:
        return _build_index(CORPUS_FOR_SCORING, pipeline=nltk_pipeline())

    def test_score_single_term(self, index: InvertedIndex) -> None:
        """Per-document BM25 score matches rank_bm25 using epsilon=0."""
        tokenized = [doc.lower().split() for doc in CORPUS_FOR_SCORING]
        bm25_ref = BM25Okapi(tokenized, k1=1.5, b=0.75, epsilon=0)
        scorer = BM25Scorer(index, k1=1.5, b=0.75, epsilon=0)

        for doc_id in range(len(CORPUS_FOR_SCORING)):
            actual = scorer.score("cat", doc_id)
            expected = bm25_ref.get_scores(["cat"])[doc_id]
            assert math.isclose(actual, expected, rel_tol=1e-6), (
                f"Doc {doc_id}: actual={actual}, expected={expected}"
            )

    def test_score_multi_term(self, index: InvertedIndex) -> None:
        """Multi-term BM25 scores match rank_bm25 using epsilon=0."""
        tokenized = [doc.lower().split() for doc in CORPUS_FOR_SCORING]
        bm25_ref = BM25Okapi(tokenized, k1=1.5, b=0.75, epsilon=0)
        scorer = BM25Scorer(index, k1=1.5, b=0.75, epsilon=0)

        query_tokens = ["cat", "dog"]
        expected_scores = bm25_ref.get_scores(query_tokens)
        for doc_id in range(len(CORPUS_FOR_SCORING)):
            actual = sum(scorer.score(t, doc_id) for t in query_tokens)
            expected = expected_scores[doc_id]
            assert math.isclose(actual, expected, rel_tol=1e-6), (
                f"Doc {doc_id}: actual={actual}, expected={expected}"
            )

    def test_score_batch(self, index: InvertedIndex) -> None:
        """score_batch returns results sorted by descending score."""
        tokenized = [doc.lower().split() for doc in CORPUS_FOR_SCORING]
        bm25_ref = BM25Okapi(tokenized, k1=1.5, b=0.75, epsilon=0)
        scorer = BM25Scorer(index, k1=1.5, b=0.75, epsilon=0)

        query_tokens = ["cat", "dog"]
        candidates = list(range(len(CORPUS_FOR_SCORING)))
        scored = scorer.score_batch(query_tokens, candidates)

        assert len(scored) > 0
        for i in range(len(scored) - 1):
            assert scored[i][1] >= scored[i + 1][1]

        expected_scores = bm25_ref.get_scores(query_tokens)
        for doc_id, actual_score in scored:
            expected = expected_scores[doc_id]
            assert math.isclose(actual_score, expected, rel_tol=1e-6), (
                f"Doc {doc_id}: actual={actual_score}, expected={expected}"
            )

    def test_k1_parameter_effect(self, index: InvertedIndex) -> None:
        """Increasing k1 reduces saturation effect."""
        scorer_low = BM25Scorer(index, k1=0.5, b=0.75, epsilon=0.25)
        scorer_high = BM25Scorer(index, k1=3.0, b=0.75, epsilon=0.25)

        score_low_0 = scorer_low.score("cat", 0)
        score_low_2 = scorer_low.score("cat", 2)
        score_high_0 = scorer_high.score("cat", 0)
        score_high_2 = scorer_high.score("cat", 2)

        assert score_low_2 > score_low_0
        assert score_high_2 > score_high_0

        ratio_low = score_low_2 / score_low_0
        ratio_high = score_high_2 / score_high_0
        assert not math.isclose(ratio_low, ratio_high, rel_tol=1e-3)

    def test_b_parameter_effect(self, index: InvertedIndex) -> None:
        """Increasing b gives more length normalisation."""
        scorer_low_b = BM25Scorer(index, k1=1.5, b=0.0, epsilon=0.25)
        scorer_high_b = BM25Scorer(index, k1=1.5, b=1.0, epsilon=0.25)

        score_low_b_1 = scorer_low_b.score("the", 1)
        score_low_b_4 = scorer_low_b.score("the", 4)
        score_high_b_1 = scorer_high_b.score("the", 1)
        score_high_b_4 = scorer_high_b.score("the", 4)

        # Short doc (doc4: 3 tokens) should benefit more with full length
        # normalisation compared to longer doc (doc1: 5 tokens)
        ratio_low = score_low_b_4 / score_low_b_1 if score_low_b_1 > 0 else 0.0
        ratio_high = score_high_b_4 / score_high_b_1 if score_high_b_1 > 0 else 0.0
        assert ratio_high >= ratio_low - 1e-10

    def test_score_oov_term(self, index: InvertedIndex) -> None:
        """OOV terms return 0.0."""
        scorer = BM25Scorer(index, k1=1.5, b=0.75, epsilon=0.25)
        assert scorer.score("xyznonexistent", 0) == 0.0

    def test_score_invalid_doc_id(self, index: InvertedIndex) -> None:
        """Invalid doc_id returns 0.0."""
        scorer = BM25Scorer(index, k1=1.5, b=0.75, epsilon=0.25)
        assert scorer.score("cat", 999) == 0.0

    def test_score_batch_empty_candidates(self, index: InvertedIndex) -> None:
        """Empty candidates list returns empty list."""
        scorer = BM25Scorer(index, k1=1.5, b=0.75, epsilon=0.25)
        assert scorer.score_batch(["cat"], []) == []

    def test_score_batch_empty_terms(self, index: InvertedIndex) -> None:
        """Empty terms list returns empty list."""
        scorer = BM25Scorer(index, k1=1.5, b=0.75, epsilon=0.25)
        assert scorer.score_batch([], [0, 1]) == []

    def test_score_batch_all_oov(self, index: InvertedIndex) -> None:
        """All OOV terms return empty list."""
        scorer = BM25Scorer(index, k1=1.5, b=0.75, epsilon=0.25)
        assert scorer.score_batch(["xyz1", "xyz2"], [0, 1]) == []


# ===================================================================
# TestTfidfScorer
# ===================================================================


class TestTfidfScorer:
    """Tests for TfidfScorer, cross-validated against sklearn."""

    @pytest.fixture
    def index(self) -> InvertedIndex:
        return _build_index(CORPUS_FOR_SCORING, pipeline=nltk_pipeline())

    @staticmethod
    def _tfidf_expected(
        corpus: List[str],
        query_terms: List[str],
        smooth_idf: bool,
        sublinear_tf: bool,
    ) -> List[float]:
        """Compute expected per-document TF-IDF scores using sklearn.

        Uses ``norm=None`` and a token pattern matching whitespace split
        to align with the BM25 pipeline behavior.
        """
        vec = TfidfVectorizer(
            token_pattern=r"(?u)\S+",
            lowercase=True,
            norm=None,
            sublinear_tf=sublinear_tf,
            smooth_idf=smooth_idf,
        )
        matrix = vec.fit_transform(corpus)
        feature_names = vec.get_feature_names_out()
        doc_scores = []
        for doc_id in range(len(corpus)):
            total = 0.0
            for term in query_terms:
                if term in feature_names:
                    idx = list(feature_names).index(term)
                    total += matrix[doc_id, idx]
            doc_scores.append(total)
        return doc_scores

    def test_score_smooth_sublinear(self, index: InvertedIndex) -> None:
        """TF-IDF with smooth_idf=True, sublinear_tf=True matches sklearn."""
        scorer = TfidfScorer(index, smooth_idf=True, sublinear_tf=True)
        query_terms = ["cat", "dog"]
        expected = self._tfidf_expected(
            CORPUS_FOR_SCORING, query_terms, smooth_idf=True, sublinear_tf=True
        )
        for doc_id in range(len(CORPUS_FOR_SCORING)):
            actual = sum(scorer.score(t, doc_id) for t in query_terms)
            assert math.isclose(actual, expected[doc_id], rel_tol=1e-6), (
                f"Doc {doc_id}: actual={actual}, expected={expected[doc_id]}"
            )

    def test_score_smooth_linear(self, index: InvertedIndex) -> None:
        """TF-IDF with smooth_idf=True, sublinear_tf=False matches sklearn."""
        scorer = TfidfScorer(index, smooth_idf=True, sublinear_tf=False)
        query_terms = ["cat", "dog"]
        expected = self._tfidf_expected(
            CORPUS_FOR_SCORING, query_terms, smooth_idf=True, sublinear_tf=False
        )
        for doc_id in range(len(CORPUS_FOR_SCORING)):
            actual = sum(scorer.score(t, doc_id) for t in query_terms)
            assert math.isclose(actual, expected[doc_id], rel_tol=1e-6), (
                f"Doc {doc_id}: actual={actual}, expected={expected[doc_id]}"
            )

    def test_score_raw_idf_linear(self, index: InvertedIndex) -> None:
        """TF-IDF with smooth_idf=False, sublinear_tf=False matches sklearn."""
        scorer = TfidfScorer(index, smooth_idf=False, sublinear_tf=False)
        query_terms = ["cat"]
        expected = self._tfidf_expected(
            CORPUS_FOR_SCORING, query_terms, smooth_idf=False, sublinear_tf=False
        )
        for doc_id in range(len(CORPUS_FOR_SCORING)):
            actual = scorer.score("cat", doc_id)
            assert math.isclose(actual, expected[doc_id], rel_tol=1e-6), (
                f"Doc {doc_id}: actual={actual}, expected={expected[doc_id]}"
            )

    def test_score_batch(self, index: InvertedIndex) -> None:
        """score_batch returns sorted descending scores."""
        scorer = TfidfScorer(index, smooth_idf=True, sublinear_tf=True)
        candidates = list(range(len(CORPUS_FOR_SCORING)))
        scored = scorer.score_batch(["cat", "dog"], candidates)
        assert len(scored) > 0
        for i in range(len(scored) - 1):
            assert scored[i][1] >= scored[i + 1][1]

    def test_score_oov_term(self, index: InvertedIndex) -> None:
        """OOV terms return 0.0."""
        scorer = TfidfScorer(index, smooth_idf=True, sublinear_tf=True)
        assert scorer.score("xyznonexistent", 0) == 0.0

    def test_score_invalid_doc_id(self, index: InvertedIndex) -> None:
        """Invalid doc_id returns 0.0."""
        scorer = TfidfScorer(index, smooth_idf=True, sublinear_tf=True)
        assert scorer.score("cat", 999) == 0.0

    def test_score_batch_empty_candidates(self, index: InvertedIndex) -> None:
        """Empty candidates list returns empty list."""
        scorer = TfidfScorer(index, smooth_idf=True, sublinear_tf=True)
        assert scorer.score_batch(["cat"], []) == []

    def test_score_batch_empty_terms(self, index: InvertedIndex) -> None:
        """Empty terms list returns empty list."""
        scorer = TfidfScorer(index, smooth_idf=True, sublinear_tf=True)
        assert scorer.score_batch([], [0, 1]) == []


# ===================================================================
# TestQueryProcessor
# ===================================================================


class TestQueryProcessor:
    """End-to-end tests for QueryProcessor."""

    @pytest.fixture
    def processor(self) -> QueryProcessor:
        index = _build_index(SHORT_CORPUS, pipeline=nltk_pipeline())
        return QueryProcessor(index, nltk_pipeline())

    def test_search_basic(self, processor: QueryProcessor) -> None:
        """Basic ranked search returns results."""
        results = processor.search("cat mat", top_k=5)
        assert len(results) > 0
        assert all(isinstance(doc_id, int) for doc_id, _ in results)
        assert all(isinstance(score, float) for _, score in results)
        for i in range(len(results) - 1):
            assert results[i][1] >= results[i + 1][1]

    def test_search_top_k(self, processor: QueryProcessor) -> None:
        """top_k limits the number of results."""
        results = processor.search("the mat", top_k=2)
        assert len(results) <= 2

    def test_search_boolean_routing_and(self, processor: QueryProcessor) -> None:
        """Boolean AND queries are routed to BooleanRetrieval."""
        results = processor.search("cat AND mat", top_k=10)
        assert len(results) == 1
        assert results[0][0] == 0
        assert results[0][1] == 1.0

    def test_search_boolean_routing_or(self, processor: QueryProcessor) -> None:
        """Boolean OR query works."""
        results = processor.search("cat OR dog", top_k=10)
        assert len(results) >= 2

    def test_search_boolean_routing_not(self, processor: QueryProcessor) -> None:
        """Boolean NOT query works."""
        results = processor.search("cat AND NOT dog", top_k=10)
        assert len(results) >= 1

    def test_search_empty_query(self, processor: QueryProcessor) -> None:
        """Empty query returns empty list."""
        assert processor.search("", top_k=10) == []

    def test_search_tfidf_scorer(self, processor: QueryProcessor) -> None:
        """Using tfidf scorer works."""
        results = processor.search("cat mat", top_k=5, scorer="tfidf")
        assert len(results) > 0

    def test_search_k1_override(self, processor: QueryProcessor) -> None:
        """Overriding k1 and b via **scorer_kwargs works."""
        results_default = processor.search("cat mat", top_k=5, scorer="bm25")
        results_custom = processor.search(
            "cat mat", top_k=5, scorer="bm25", k1=0.5, b=0.5
        )
        if results_default and results_custom:
            assert results_default != results_custom

    def test_search_batch(self, processor: QueryProcessor) -> None:
        """Batch search returns dict of results."""
        queries = ["cat mat", "dog yard"]
        results = processor.search_batch(queries, top_k=5)
        assert isinstance(results, dict)
        assert len(results) == 2
        for q in queries:
            assert q in results
            assert isinstance(results[q], list)

    def test_search_batch_boolean(self, processor: QueryProcessor) -> None:
        """Batch search handles boolean queries."""
        queries = ["cat AND mat", "dog OR bird"]
        results = processor.search_batch(queries, top_k=5)
        assert len(results) == 2

    def test_search_unknown_scorer(self, processor: QueryProcessor) -> None:
        """Unknown scorer raises ValueError."""
        with pytest.raises(ValueError, match="Unknown scorer"):
            processor.search("cat mat", top_k=5, scorer="unknown")

    def test_processor_candidate_strategy(self, processor: QueryProcessor) -> None:
        """processor.candidate_strategy is UnionCandidateStrategy by default."""
        assert isinstance(processor.candidate_strategy, UnionCandidateStrategy)

    def test_processor_scorer_starts_none(self, processor: QueryProcessor) -> None:
        """processor.scorer is None before any search."""
        assert processor.scorer is None


# ===================================================================
# TestScorerEdgeCases
# ===================================================================


class TestScorerEdgeCases:
    """Edge-case tests for scorers."""

    @pytest.fixture
    def index(self) -> InvertedIndex:
        return _build_index(SHORT_CORPUS, pipeline=nltk_pipeline())

    def test_bm25_empty_terms(self, index: InvertedIndex) -> None:
        """BM25 score_batch with empty terms returns []."""
        scorer = BM25Scorer(index)
        assert scorer.score_batch([], [0, 1]) == []

    def test_bm25_oov_terms(self, index: InvertedIndex) -> None:
        """BM25 score_batch with only OOV terms returns []."""
        scorer = BM25Scorer(index)
        assert scorer.score_batch(["xyz1", "xyz2"], [0, 1]) == []

    def test_bm25_empty_candidates(self, index: InvertedIndex) -> None:
        """BM25 score_batch with empty candidates returns []."""
        scorer = BM25Scorer(index)
        assert scorer.score_batch(["cat"], []) == []

    def test_tfidf_empty_terms(self, index: InvertedIndex) -> None:
        """TF-IDF score_batch with empty terms returns []."""
        scorer = TfidfScorer(index)
        assert scorer.score_batch([], [0, 1]) == []

    def test_tfidf_oov_terms(self, index: InvertedIndex) -> None:
        """TF-IDF score_batch with only OOV terms returns []."""
        scorer = TfidfScorer(index)
        assert scorer.score_batch(["xyz1", "xyz2"], [0, 1]) == []

    def test_tfidf_empty_candidates(self, index: InvertedIndex) -> None:
        """TF-IDF score_batch with empty candidates returns []."""
        scorer = TfidfScorer(index)
        assert scorer.score_batch(["cat"], []) == []

    def test_bm25_score_oov_doc_id(self, index: InvertedIndex) -> None:
        """BM25 score with invalid doc_id returns 0.0."""
        scorer = BM25Scorer(index)
        assert scorer.score("cat", 9999) == 0.0

    def test_tfidf_score_oov_doc_id(self, index: InvertedIndex) -> None:
        """TF-IDF score with invalid doc_id returns 0.0."""
        scorer = TfidfScorer(index)
        assert scorer.score("cat", 9999) == 0.0

    def test_bm25_score_oov_term(self, index: InvertedIndex) -> None:
        """BM25 score with OOV term returns 0.0."""
        scorer = BM25Scorer(index)
        assert scorer.score("nonexistent", 0) == 0.0

    def test_tfidf_score_oov_term(self, index: InvertedIndex) -> None:
        """TF-IDF score with OOV term returns 0.0."""
        scorer = TfidfScorer(index)
        assert scorer.score("nonexistent", 0) == 0.0

    def test_bm25_score_zero_tf(self, index: InvertedIndex) -> None:
        """BM25 score with term not in doc returns 0.0."""
        scorer = BM25Scorer(index)
        # "cat" is only in doc0
        assert scorer.score("cat", 1) == 0.0

    def test_tfidf_score_zero_tf(self, index: InvertedIndex) -> None:
        """TF-IDF score with term not in doc returns 0.0."""
        scorer = TfidfScorer(index)
        assert scorer.score("cat", 1) == 0.0
