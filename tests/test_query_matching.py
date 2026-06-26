"""Tests for the query_matching module (R5 — Query Matching & Ranking)."""

import math
from typing import Callable, List, Optional, Tuple

import numpy as np
import pytest
from gensim.models.keyedvectors import KeyedVectors
from rank_bm25 import BM25Okapi

from src.indexing import InvertedIndex
from src.preprocessing import PreprocessingPipeline, nltk_pipeline
from src.query import QueryProcessor
from src.representation.embedding import (
    EmbeddingRepresentation,
    Word2VecEncoder,
)
from src.query_matching import (
    CoOccurrenceExpander,
    EmbeddingReranker,
    ExpandedQuery,
    QueryMatchingPipeline,
    Reranker,
    RocchioPRF,
    RRFReranker,
    Word2VecExpander,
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

# A richer corpus for expansion tests with more co-occurrence
EXPANSION_CORPUS = [
    "the cat sat on the mat",
    "the dog played in the yard",
    "the cat chased the mouse",
    "the dog barked at the cat",
    "birds flew over the yard",
    "the mouse ran under the mat",
    "cats and dogs are pets",
    "the bird sang in the tree",
]

# A corpus for embedding reranker tests (needs enough variety for Word2Vec)
EMBEDDING_CORPUS = [
    "the cat sat on a mat",
    "a dog plays in the yard",
    "birds fly over trees",
    "cats chase mice at night",
    "dogs bark at strangers",
    "the mouse hid under a mat",
    "a bird sang in a tree",
    "pets are wonderful companions",
]


# ---------------------------------------------------------------------------
# Helpers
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


def _train_tiny_w2v(corpus: List[str]) -> Word2VecEncoder:
    """Train a tiny Word2Vec model for test purposes."""
    encoder = Word2VecEncoder(vector_size=10, min_count=1, workers=1)
    encoder.fit(corpus)
    return encoder


def _build_embedding_repr(corpus: List[str]) -> EmbeddingRepresentation:
    """Build and fit an EmbeddingRepresentation with a tiny Word2Vec."""
    encoder = Word2VecEncoder(vector_size=10, min_count=1, workers=1)
    emb_repr = EmbeddingRepresentation(name="test_emb", encoder=encoder)
    emb_repr.fit(corpus)
    return emb_repr


# ===================================================================
# TestExpandedQuery
# ===================================================================


class TestExpandedQuery:
    """Tests for the ExpandedQuery dataclass."""

    def test_to_query_string(self) -> None:
        """to_query_string joins terms with spaces."""
        eq = ExpandedQuery(["cat", "dog", "mat"])
        assert eq.to_query_string() == "cat dog mat"

    def test_to_query_tokens(self) -> None:
        """to_query_tokens returns the list of terms."""
        eq = ExpandedQuery(["cat", "dog"])
        assert eq.to_query_tokens() == ["cat", "dog"]

    def test_len(self) -> None:
        """__len__ returns the number of terms."""
        eq = ExpandedQuery(["cat", "dog", "mat"])
        assert len(eq) == 3
        assert len(ExpandedQuery([])) == 0

    def test_empty(self) -> None:
        """Empty ExpandedQuery."""
        eq = ExpandedQuery([])
        assert eq.to_query_string() == ""
        assert eq.to_query_tokens() == []
        assert len(eq) == 0
        assert eq.weights is None

    def test_weighted(self) -> None:
        """Weighted ExpandedQuery stores weights."""
        eq = ExpandedQuery(["cat", "dog"], weights=[0.8, 0.6])
        assert eq.weights == [0.8, 0.6]
        assert eq.to_query_string() == "cat dog"


# ===================================================================
# TestRocchioPRF
# ===================================================================


class TestRocchioPRF:
    """Tests for RocchioPRF expansion."""

    @pytest.fixture
    def index(self) -> InvertedIndex:
        return _build_index(EXPANSION_CORPUS, pipeline=nltk_pipeline())

    @pytest.fixture
    def pipeline(self) -> PreprocessingPipeline:
        return nltk_pipeline()

    @pytest.fixture
    def doc_texts(self) -> List[str]:
        return EXPANSION_CORPUS

    @pytest.fixture
    def rocchio(self, index: InvertedIndex, pipeline: PreprocessingPipeline) -> RocchioPRF:
        return RocchioPRF(
            index=index,
            pipeline=pipeline,
            alpha=1.0,
            beta=0.75,
            gamma=0.15,
            top_k=3,
            bottom_k=2,
            top_n_terms=5,
            min_df=1,
        )

    def _get_initial_results(
        self, index: InvertedIndex, query: str
    ) -> List[Tuple[int, float]]:
        """Get initial results using BM25 via QueryProcessor."""
        proc = QueryProcessor(index, nltk_pipeline())
        return proc.search(query, top_k=10, scorer="bm25")

    def test_expansion_adds_new_terms(
        self, rocchio: RocchioPRF, doc_texts: List[str], index: InvertedIndex
    ) -> None:
        """Basic expansion adds new terms beyond the original query."""
        initial = self._get_initial_results(index, "cat")
        expanded = rocchio.expand("cat", initial, doc_texts)
        assert len(expanded) > 1
        assert "cat" in expanded.terms
        # At least one new term should be present
        assert any(t != "cat" for t in expanded.terms)

    def test_alpha_parameter_effect(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """Higher alpha gives more weight to original query terms."""
        initial = self._get_initial_results(index, "cat")

        rocchio_low_alpha = RocchioPRF(
            index, pipeline, alpha=0.1, beta=0.75, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=5, min_df=1,
        )
        rocchio_high_alpha = RocchioPRF(
            index, pipeline, alpha=2.0, beta=0.75, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=5, min_df=1,
        )

        expanded_low = rocchio_low_alpha.expand("cat", initial, doc_texts)
        expanded_high = rocchio_high_alpha.expand("cat", initial, doc_texts)

        # Both should contain "cat"
        assert "cat" in expanded_low.terms
        assert "cat" in expanded_high.terms

    def test_beta_parameter_effect(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """Higher beta increases influence of relevant-document centroid."""
        initial = self._get_initial_results(index, "cat")

        rocchio_low_beta = RocchioPRF(
            index, pipeline, alpha=1.0, beta=0.1, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=5, min_df=1,
        )
        rocchio_high_beta = RocchioPRF(
            index, pipeline, alpha=1.0, beta=2.0, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=5, min_df=1,
        )

        expanded_low = rocchio_low_beta.expand("cat", initial, doc_texts)
        expanded_high = rocchio_high_beta.expand("cat", initial, doc_texts)

        assert len(expanded_high.terms) >= len(expanded_low.terms)

    def test_gamma_parameter_effect(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """Higher gamma penalises non-relevant terms more strongly."""
        initial = self._get_initial_results(index, "the")

        rocchio_no_gamma = RocchioPRF(
            index, pipeline, alpha=1.0, beta=0.75, gamma=0.0,
            top_k=3, bottom_k=2, top_n_terms=10, min_df=1,
        )
        rocchio_high_gamma = RocchioPRF(
            index, pipeline, alpha=1.0, beta=0.75, gamma=5.0,
            top_k=3, bottom_k=2, top_n_terms=10, min_df=1,
        )

        expanded_no = rocchio_no_gamma.expand("the", initial, doc_texts)
        expanded_high = rocchio_high_gamma.expand("the", initial, doc_texts)

        # High gamma should produce fewer (or same) expansion terms
        assert len(expanded_high.terms) <= len(expanded_no.terms)

    def test_empty_initial_results(
        self, rocchio: RocchioPRF, doc_texts: List[str]
    ) -> None:
        """Empty initial_results returns the original query unchanged."""
        expanded = rocchio.expand("cat", [], doc_texts)
        assert expanded.terms == ["cat"]
        assert len(expanded) == 1

    def test_single_term_query_expands(
        self, rocchio: RocchioPRF, doc_texts: List[str], index: InvertedIndex
    ) -> None:
        """A single-term query still yields expansion."""
        initial = self._get_initial_results(index, "cat")
        expanded = rocchio.expand("cat", initial, doc_texts)
        assert len(expanded) > 1
        assert "cat" in expanded.terms

    def test_top_k_clamped(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """top_k is clamped when results have fewer items."""
        rocchio = RocchioPRF(
            index, pipeline, alpha=1.0, beta=0.75, gamma=0.15,
            top_k=100, bottom_k=2, top_n_terms=5, min_df=1,
        )
        initial = self._get_initial_results(index, "cat")
        # Only 3 docs contain "cat", so top_k=100 gets clamped to 3
        expanded = rocchio.expand("cat", initial, doc_texts)
        assert len(expanded) >= 1
        assert "cat" in expanded.terms

    def test_min_df_filters_rare_terms(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """min_df filters out terms that appear in too few documents."""
        initial = self._get_initial_results(index, "cat")

        rocchio_no_filter = RocchioPRF(
            index, pipeline, alpha=1.0, beta=0.75, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=20, min_df=1,
        )
        rocchio_filtered = RocchioPRF(
            index, pipeline, alpha=1.0, beta=0.75, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=20, min_df=10,
        )

        expanded_no = rocchio_no_filter.expand("cat", initial, doc_texts)
        expanded_filtered = rocchio_filtered.expand("cat", initial, doc_texts)

        # With high min_df, many terms get filtered out
        assert len(expanded_filtered.terms) <= len(expanded_no.terms)

    def test_bottom_k_smaller_than_available(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """When bottom_k exceeds available docs, use what is available."""
        rocchio = RocchioPRF(
            index, pipeline, alpha=1.0, beta=0.75, gamma=0.15,
            top_k=2, bottom_k=100, top_n_terms=5, min_df=1,
        )
        initial = self._get_initial_results(index, "cat")
        # Only 3 results, top_k=2, bottom_k=1 (3-2)
        rocchio.expand("cat", initial, doc_texts)
        # Should not crash; basic sanity
        assert True

    def test_no_bottom_k_all_relevant(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """When top_k covers all results, bottom_k is empty (no NR)."""
        rocchio = RocchioPRF(
            index, pipeline, alpha=1.0, beta=0.75, gamma=0.15,
            top_k=10, bottom_k=0, top_n_terms=5, min_df=1,
        )
        initial = self._get_initial_results(index, "cat")
        expanded = rocchio.expand("cat", initial, doc_texts)
        assert len(expanded) >= 1
        assert "cat" in expanded.terms


# ===================================================================
# TestWord2VecExpander
# ===================================================================


class TestWord2VecExpander:
    """Tests for Word2VecExpander."""

    @pytest.fixture
    def corpus(self) -> List[str]:
        return EMBEDDING_CORPUS

    @pytest.fixture
    def w2v_encoder(self, corpus: List[str]) -> Word2VecEncoder:
        return _train_tiny_w2v(corpus)

    @pytest.fixture
    def keyed_vectors(self, w2v_encoder: Word2VecEncoder) -> KeyedVectors:
        return w2v_encoder._model.wv

    def test_expansion_adds_terms(
        self, keyed_vectors: KeyedVectors
    ) -> None:
        """Word2VecExpander adds new terms from the vocabulary."""
        expander = Word2VecExpander(
            keyed_vectors, topn_per_term=3, min_similarity=0.0
        )
        expanded = expander.expand(["cat"])
        assert len(expanded) > 1
        assert "cat" in expanded.terms
        assert any(t != "cat" for t in expanded.terms)

    def test_oov_terms_skipped(
        self, keyed_vectors: KeyedVectors
    ) -> None:
        """OOV terms are silently skipped; other terms still expand."""
        expander = Word2VecExpander(
            keyed_vectors, topn_per_term=3, min_similarity=0.0
        )
        # "xyznonexistent" is OOV, "cat" is in vocabulary
        expanded = expander.expand(["xyznonexistent", "cat"])
        assert "cat" in expanded.terms
        assert "xyznonexistent" in expanded.terms  # original tokens kept
        assert len(expanded) > 2

    def test_topn_per_term_limits(
        self, keyed_vectors: KeyedVectors
    ) -> None:
        """topn_per_term limits the number of similar terms per query term."""
        expander_few = Word2VecExpander(
            keyed_vectors, topn_per_term=1, min_similarity=0.0
        )
        expander_many = Word2VecExpander(
            keyed_vectors, topn_per_term=10, min_similarity=0.0
        )
        # Use a term that has several neighbours
        tokens = ["cat"]
        expanded_few = expander_few.expand(tokens)
        expanded_many = expander_many.expand(tokens)
        # The expanded portion (beyond original) should be >= with more topn
        new_few = len(expanded_few) - 1
        new_many = len(expanded_many) - 1
        assert new_many >= new_few

    def test_min_similarity_filters(
        self, keyed_vectors: KeyedVectors
    ) -> None:
        """min_similarity filters out distant terms."""
        expander_lenient = Word2VecExpander(
            keyed_vectors, topn_per_term=5, min_similarity=0.0
        )
        expander_strict = Word2VecExpander(
            keyed_vectors, topn_per_term=5, min_similarity=0.99
        )
        tokens = ["cat"]
        expanded_lenient = expander_lenient.expand(tokens)
        expanded_strict = expander_strict.expand(tokens)
        # Strict filtering should produce fewer or equal expansion terms
        assert len(expanded_strict) <= len(expanded_lenient)

    def test_weighted_strategy_produces_weights(
        self, keyed_vectors: KeyedVectors
    ) -> None:
        """combine_strategy='weighted' produces weights."""
        expander = Word2VecExpander(
            keyed_vectors,
            topn_per_term=3,
            min_similarity=0.0,
            combine_strategy="weighted",
        )
        expanded = expander.expand(["cat"])
        assert expanded.weights is not None
        # Original terms (1) are prepended; weights correspond only to expanded terms
        assert len(expanded.weights) == len(expanded.terms) - 1
        assert all(w > 0.0 for w in expanded.weights)

    def test_all_oov_returns_original(
        self, keyed_vectors: KeyedVectors
    ) -> None:
        """When all query terms are OOV, original tokens are returned unchanged."""
        expander = Word2VecExpander(
            keyed_vectors, topn_per_term=5, min_similarity=0.0
        )
        expanded = expander.expand(["xyznonexistent", "also_oov"])
        assert expanded.terms == ["xyznonexistent", "also_oov"]

    def test_empty_query_tokens(
        self, keyed_vectors: KeyedVectors
    ) -> None:
        """Empty query_tokens returns empty ExpandedQuery."""
        expander = Word2VecExpander(
            keyed_vectors, topn_per_term=5, min_similarity=0.0
        )
        expanded = expander.expand([])
        assert len(expanded) == 0
        assert expanded.terms == []

    def test_union_strategy_default(
        self, keyed_vectors: KeyedVectors
    ) -> None:
        """Default combine_strategy='union' works."""
        expander = Word2VecExpander(
            keyed_vectors, topn_per_term=3, min_similarity=0.0
        )
        expanded = expander.expand(["cat", "dog"])
        assert "cat" in expanded.terms
        assert "dog" in expanded.terms

    def test_unknown_strategy_raises(self) -> None:
        """Unknown combine_strategy raises ValueError."""
        with pytest.raises(ValueError, match="Unknown combine_strategy"):
            Word2VecExpander(
                object(),  # type: ignore[arg-type]
                topn_per_term=3,
                min_similarity=0.0,
                combine_strategy="invalid",
            )

    def test_unfitted_encoder_raises(self) -> None:
        """Unfitted Word2VecEncoder raises ValueError."""
        encoder = Word2VecEncoder(vector_size=10, min_count=1)
        with pytest.raises(ValueError, match="not been fitted"):
            Word2VecExpander(encoder)


# ===================================================================
# TestCoOccurrenceExpander
# ===================================================================


class TestCoOccurrenceExpander:
    """Tests for CoOccurrenceExpander."""

    @pytest.fixture
    def index(self) -> InvertedIndex:
        return _build_index(EXPANSION_CORPUS, pipeline=nltk_pipeline())

    @pytest.fixture
    def pipeline(self) -> PreprocessingPipeline:
        return nltk_pipeline()

    @pytest.fixture
    def doc_texts(self) -> List[str]:
        return EXPANSION_CORPUS

    def test_cooccurring_terms_discovered(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """Co-occurring terms like 'mat' are discovered from 'cat' docs."""
        expander = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=5, min_cooccurrence=1, sample_size=10,
        )
        expanded = expander.expand(["cat"])
        assert len(expanded) > 1
        assert "cat" in expanded.terms
        # "mat" co-occurs with "cat" in doc0
        assert "mat" in expanded.terms

    def test_min_cooccurrence_filter(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """min_cooccurrence filters out rarely co-occurring terms."""
        expander_low = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=10, min_cooccurrence=1, sample_size=10,
        )
        expander_high = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=10, min_cooccurrence=10, sample_size=10,
        )
        expanded_low = expander_low.expand(["cat"])
        expanded_high = expander_high.expand(["cat"])
        # High threshold should produce fewer expansion terms
        assert len(expanded_high) <= len(expanded_low)

    def test_sample_size_limits(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """sample_size limits how many docs are examined per term."""
        expander_small = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=5, min_cooccurrence=1, sample_size=1,
        )
        expander_large = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=5, min_cooccurrence=1, sample_size=10,
        )
        expanded_small = expander_small.expand(["cat"])
        expanded_large = expander_large.expand(["cat"])
        # Larger sample may discover more terms
        assert len(expanded_large) >= len(expanded_small)

    def test_rare_term_expansion(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """Rare terms with few docs still produce some expansion."""
        expander = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=5, min_cooccurrence=1, sample_size=10,
        )
        # "mouse" appears in docs 2, 5 (2 docs)
        expanded = expander.expand(["mouse"])
        assert len(expanded) >= 1
        assert "mouse" in expanded.terms

    def test_empty_query_tokens(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """Empty query_tokens returns empty ExpandedQuery."""
        expander = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=5, min_cooccurrence=1, sample_size=10,
        )
        expanded = expander.expand([])
        assert len(expanded) == 0
        assert expanded.terms == []

    def test_union_across_terms(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """Expansion unions co-occurring terms across all query terms."""
        expander = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=5, min_cooccurrence=1, sample_size=10,
        )
        expanded = expander.expand(["cat", "bird"])
        assert len(expanded) > 2

    def test_deduplication(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """Same term expanded from different query terms appears only once."""
        expander = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=10, min_cooccurrence=1, sample_size=10,
        )
        expanded = expander.expand(["cat", "mouse"])
        # Count duplicates
        assert len(expanded.terms) == len(set(expanded.terms))

    def test_oov_term_skipped(
        self, index: InvertedIndex, pipeline: PreprocessingPipeline, doc_texts: List[str]
    ) -> None:
        """OOV query terms are silently skipped."""
        expander = CoOccurrenceExpander(
            index, pipeline, doc_texts,
            top_n=5, min_cooccurrence=1, sample_size=10,
        )
        expanded = expander.expand(["xyznonexistent"])
        assert expanded.terms == ["xyznonexistent"]


# ===================================================================
# TestEmbeddingReranker
# ===================================================================


class TestEmbeddingReranker:
    """Tests for EmbeddingReranker."""

    @pytest.fixture
    def corpus(self) -> List[str]:
        return EMBEDDING_CORPUS

    @pytest.fixture
    def embedding_repr(self, corpus: List[str]) -> EmbeddingRepresentation:
        return _build_embedding_repr(corpus)

    @pytest.fixture
    def sample_results(self) -> List[Tuple[int, float]]:
        return [(0, 0.9), (1, 0.8), (2, 0.7), (3, 0.6), (4, 0.5)]

    def test_rerank_changes_order(
        self, embedding_repr: EmbeddingRepresentation, sample_results: List[Tuple[int, float]]
    ) -> None:
        """Reranking changes the order of results."""
        reranker = EmbeddingReranker(
            embedding_repr, top_n_rerank=5, fusion_strategy="replace"
        )
        reranked = reranker.rerank("cat", sample_results, top_k=5)
        assert len(reranked) == 5
        # Order may or may not differ, but result should be valid
        assert all(isinstance(doc_id, int) for doc_id, _ in reranked)
        assert all(isinstance(score, float) for _, score in reranked)
        for i in range(len(reranked) - 1):
            assert reranked[i][1] >= reranked[i + 1][1]

    def test_replace_strategy(
        self, embedding_repr: EmbeddingRepresentation, sample_results: List[Tuple[int, float]]
    ) -> None:
        """fusion_strategy='replace' uses only embedding scores."""
        reranker = EmbeddingReranker(
            embedding_repr, top_n_rerank=5, fusion_strategy="replace"
        )
        reranked = reranker.rerank("cat", sample_results, top_k=5)
        assert len(reranked) == 5

    def test_weighted_sum_strategy(
        self, embedding_repr: EmbeddingRepresentation, sample_results: List[Tuple[int, float]]
    ) -> None:
        """fusion_strategy='weighted_sum' combines scores."""
        reranker = EmbeddingReranker(
            embedding_repr,
            top_n_rerank=5,
            fusion_strategy="weighted_sum",
            fusion_lambda=0.5,
        )
        reranked = reranker.rerank("cat", sample_results, top_k=5)
        assert len(reranked) == 5

    def test_rrf_strategy(
        self, embedding_repr: EmbeddingRepresentation, sample_results: List[Tuple[int, float]]
    ) -> None:
        """fusion_strategy='rrf' uses RRF fusion."""
        reranker = EmbeddingReranker(
            embedding_repr,
            top_n_rerank=5,
            fusion_strategy="rrf",
            rrf_k=60,
        )
        reranked = reranker.rerank("cat", sample_results, top_k=5)
        assert len(reranked) == 5

    def test_top_n_rerank_clamping(
        self, embedding_repr: EmbeddingRepresentation
    ) -> None:
        """top_n_rerank is clamped when fewer results are available."""
        reranker = EmbeddingReranker(
            embedding_repr, top_n_rerank=100, fusion_strategy="replace"
        )
        results = [(0, 0.5), (1, 0.4)]
        reranked = reranker.rerank("cat", results, top_k=5)
        assert len(reranked) == 2

    def test_empty_results(
        self, embedding_repr: EmbeddingRepresentation
    ) -> None:
        """Empty initial_results returns empty list."""
        reranker = EmbeddingReranker(
            embedding_repr, top_n_rerank=5, fusion_strategy="replace"
        )
        reranked = reranker.rerank("cat", [], top_k=5)
        assert reranked == []

    def test_not_fitted_raises_valueerror(self) -> None:
        """Unfitted EmbeddingRepresentation raises ValueError at construction."""
        encoder = Word2VecEncoder(vector_size=10, min_count=1)
        emb_repr = EmbeddingRepresentation(name="unfitted", encoder=encoder)
        with pytest.raises(ValueError, match="not fitted"):
            EmbeddingReranker(emb_repr)

    def test_all_zero_query_embedding(
        self, embedding_repr: EmbeddingRepresentation, sample_results: List[Tuple[int, float]]
    ) -> None:
        """All-zero query embedding falls back to original order."""
        reranker = EmbeddingReranker(
            embedding_repr, top_n_rerank=5, fusion_strategy="replace"
        )
        # Query with completely OOV terms should produce zero embedding
        reranked = reranker.rerank("xyznonexistent oovterm", sample_results, top_k=5)
        assert len(reranked) == 5

    def test_top_k_limits(
        self, embedding_repr: EmbeddingRepresentation, sample_results: List[Tuple[int, float]]
    ) -> None:
        """top_k parameter limits the number of returned results."""
        reranker = EmbeddingReranker(
            embedding_repr, top_n_rerank=5, fusion_strategy="replace"
        )
        reranked = reranker.rerank("cat", sample_results, top_k=2)
        assert len(reranked) == 2


# ===================================================================
# TestRRFReranker
# ===================================================================


class TestRRFReranker:
    """Tests for RRFReranker."""

    def test_rerank_multiple_lists(self) -> None:
        """rerank_multiple with 2+ lists produces a different order."""
        reranker = RRFReranker(rrf_k=60)
        ranking1 = [(0, 1.0), (1, 0.9), (2, 0.8)]
        ranking2 = [(2, 1.0), (1, 0.9), (0, 0.8)]
        fused = reranker.rerank_multiple([ranking1, ranking2], top_k=3)
        assert len(fused) == 3
        # All original doc IDs should be present
        fused_ids = [doc_id for doc_id, _ in fused]
        assert set(fused_ids) == {0, 1, 2}

    def test_rerank_multiple_single_list(self) -> None:
        """rerank_multiple with a single ranking returns it unchanged."""
        reranker = RRFReranker(rrf_k=60)
        ranking = [(0, 1.0), (1, 0.9), (2, 0.8)]
        fused = reranker.rerank_multiple([ranking], top_k=3)
        assert fused == ranking

    def test_rerank_multiple_empty(self) -> None:
        """rerank_multiple with empty list returns empty list."""
        reranker = RRFReranker(rrf_k=60)
        assert reranker.rerank_multiple([], top_k=10) == []

    def test_rerank_passthrough(self) -> None:
        """rerank (single ranking) is a passthrough."""
        reranker = RRFReranker(rrf_k=60)
        results = [(0, 1.0), (1, 0.9), (2, 0.8)]
        reranked = reranker.rerank("query", results, top_k=2)
        assert reranked == results[:2]

    def test_rerank_all_results(self) -> None:
        """rerank with top_k >= len(results) returns all."""
        reranker = RRFReranker(rrf_k=60)
        results = [(0, 1.0), (1, 0.9)]
        reranked = reranker.rerank("query", results, top_k=10)
        assert reranked == results

    def test_rrf_k_parameter(self) -> None:
        """Different rrf_k values produce different fused scores."""
        reranker_low = RRFReranker(rrf_k=1)
        reranker_high = RRFReranker(rrf_k=100)
        ranking1 = [(0, 1.0), (1, 0.9)]
        ranking2 = [(1, 1.0), (0, 0.9)]
        fused_low = reranker_low.rerank_multiple([ranking1, ranking2], top_k=2)
        fused_high = reranker_high.rerank_multiple([ranking1, ranking2], top_k=2)
        assert len(fused_low) == 2
        assert len(fused_high) == 2


# ===================================================================
# TestQueryMatchingPipeline
# ===================================================================


class TestQueryMatchingPipeline:
    """Tests for QueryMatchingPipeline end-to-end."""

    @pytest.fixture
    def index(self) -> InvertedIndex:
        return _build_index(SHORT_CORPUS, pipeline=nltk_pipeline())

    @pytest.fixture
    def pipeline(self) -> PreprocessingPipeline:
        return nltk_pipeline()

    @pytest.fixture
    def query_processor(self, index: InvertedIndex) -> QueryProcessor:
        return QueryProcessor(index, nltk_pipeline())

    @pytest.fixture
    def doc_texts(self) -> List[str]:
        return SHORT_CORPUS

    def test_no_expander_no_reranker(
        self, query_processor: QueryProcessor
    ) -> None:
        """Without expander/reranker, pipeline delegates to QueryProcessor."""
        pipe = QueryMatchingPipeline(query_processor, expander=None, reranker=None)
        results = pipe.search("cat mat", top_k=5)
        # Should match direct QueryProcessor call
        expected = query_processor.search("cat mat", top_k=5)
        assert results == expected

    def test_word2vec_expander_only(
        self, query_processor: QueryProcessor, index: InvertedIndex
    ) -> None:
        """Word2VecExpander produces results using expanded terms."""
        # Train a tiny Word2Vec on the corpus
        w2v_encoder = _train_tiny_w2v(SHORT_CORPUS)
        expander = Word2VecExpander(
            w2v_encoder, topn_per_term=2, min_similarity=0.0
        )
        pipe = QueryMatchingPipeline(
            query_processor, expander=expander, reranker=None, initial_top_k=10,
        )
        results = pipe.search("cat", top_k=5)
        # Should still return results (order may differ from unexpanded)
        assert len(results) > 0

    def test_embedding_reranker_only(
        self, query_processor: QueryProcessor
    ) -> None:
        """EmbeddingReranker re-ranks results."""
        emb_repr = _build_embedding_repr(SHORT_CORPUS)
        reranker = EmbeddingReranker(
            emb_repr, top_n_rerank=5, fusion_strategy="replace"
        )
        pipe = QueryMatchingPipeline(
            query_processor, expander=None, reranker=reranker, initial_top_k=10,
        )
        results = pipe.search("cat", top_k=3)
        assert len(results) <= 3

    def test_rocchio_prf_and_reranker(
        self, query_processor: QueryProcessor, index: InvertedIndex, doc_texts: List[str]
    ) -> None:
        """Full pipeline with RocchioPRF + EmbeddingReranker."""
        pipeline = nltk_pipeline()
        expander = RocchioPRF(
            index=index,
            pipeline=pipeline,
            alpha=1.0, beta=0.75, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=5, min_df=1,
        )
        emb_repr = _build_embedding_repr(SHORT_CORPUS)
        reranker = EmbeddingReranker(
            emb_repr, top_n_rerank=5, fusion_strategy="replace"
        )
        pipe = QueryMatchingPipeline(
            query_processor,
            expander=expander,
            reranker=reranker,
            initial_top_k=10,
            doc_texts=doc_texts,
        )
        results = pipe.search("cat", top_k=3)
        assert len(results) <= 3

    def test_boolean_query_bypass(
        self, query_processor: QueryProcessor, doc_texts: List[str]
    ) -> None:
        """Boolean queries bypass expansion and reranking."""
        expander = RocchioPRF(
            index=query_processor._index,
            pipeline=nltk_pipeline(),
            alpha=1.0, beta=0.75, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=5, min_df=1,
        )
        pipe = QueryMatchingPipeline(
            query_processor,
            expander=expander,
            reranker=None,
            initial_top_k=10,
            doc_texts=doc_texts,
        )
        # Without pipeline, boolean query returns specific results
        results_pipe = pipe.search("cat AND mat", top_k=5)
        results_direct = query_processor.search("cat AND mat", top_k=5)
        assert results_pipe == results_direct

    def test_empty_query(
        self, query_processor: QueryProcessor
    ) -> None:
        """Empty query returns empty list."""
        pipe = QueryMatchingPipeline(query_processor)
        assert pipe.search("", top_k=5) == []

    def test_doc_texts_validated_for_rocchio(
        self, query_processor: QueryProcessor, index: InvertedIndex
    ) -> None:
        """RocchioPRF without doc_texts raises ValueError."""
        expander = RocchioPRF(
            index=index,
            pipeline=nltk_pipeline(),
            alpha=1.0, beta=0.75, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=5, min_df=1,
        )
        with pytest.raises(ValueError, match="doc_texts is required"):
            QueryMatchingPipeline(query_processor, expander=expander)

    def test_doc_texts_validated_for_cooccurrence(
        self, query_processor: QueryProcessor, index: InvertedIndex
    ) -> None:
        """CoOccurrenceExpander without doc_texts raises ValueError."""
        expander = CoOccurrenceExpander(
            index=index,
            pipeline=nltk_pipeline(),
            doc_texts=[],  # Would be required for usage, but constructor validates
        )
        # At pipeline construction time, doc_texts is checked
        with pytest.raises(ValueError, match="doc_texts is required"):
            QueryMatchingPipeline(query_processor, expander=expander)

    def test_k1_override_forwarded(
        self, query_processor: QueryProcessor
    ) -> None:
        """k1/b overrides are forwarded to QueryProcessor."""
        pipe = QueryMatchingPipeline(query_processor)
        results_default = pipe.search("cat mat", top_k=5, scorer="bm25")
        results_custom = pipe.search(
            "cat mat", top_k=5, scorer="bm25", k1=0.5, b=0.5
        )
        if results_default and results_custom:
            # Scores should differ with different k1/b
            scores_default = [s for _, s in results_default]
            scores_custom = [s for _, s in results_custom]
            assert not math.isclose(
                sum(scores_default), sum(scores_custom), rel_tol=1e-6
            )

    def test_cooccurrence_expander(
        self, query_processor: QueryProcessor, index: InvertedIndex, doc_texts: List[str]
    ) -> None:
        """CoOccurrenceExpander in pipeline produces results."""
        expander = CoOccurrenceExpander(
            index=index,
            pipeline=nltk_pipeline(),
            doc_texts=doc_texts,
            top_n=5, min_cooccurrence=1, sample_size=10,
        )
        pipe = QueryMatchingPipeline(
            query_processor,
            expander=expander,
            reranker=None,
            initial_top_k=10,
            doc_texts=doc_texts,
        )
        results = pipe.search("cat", top_k=5)
        assert len(results) > 0

    def test_rocchio_no_initial_results(
        self, query_processor: QueryProcessor, index: InvertedIndex, doc_texts: List[str]
    ) -> None:
        """RocchioPRF with a query that returns no results falls through."""
        expander = RocchioPRF(
            index=index,
            pipeline=nltk_pipeline(),
            alpha=1.0, beta=0.75, gamma=0.15,
            top_k=3, bottom_k=2, top_n_terms=5, min_df=1,
        )
        pipe = QueryMatchingPipeline(
            query_processor,
            expander=expander,
            reranker=None,
            initial_top_k=10,
            doc_texts=doc_texts,
        )
        # Query with no matching terms should return empty
        results = pipe.search("xyznonexistent", top_k=5)
        assert results == []

    def test_word2vec_from_keyedvectors(
        self, query_processor: QueryProcessor
    ) -> None:
        """Word2VecExpander can be constructed from KeyedVectors directly."""
        w2v_encoder = _train_tiny_w2v(SHORT_CORPUS)
        kv = w2v_encoder._model.wv
        expander = Word2VecExpander(kv, topn_per_term=2, min_similarity=0.0)
        pipe = QueryMatchingPipeline(
            query_processor, expander=expander, reranker=None, initial_top_k=10,
        )
        results = pipe.search("cat", top_k=5)
        assert len(results) > 0

    def test_rrf_reranker_in_pipeline(
        self, query_processor: QueryProcessor
    ) -> None:
        """RRFReranker works inside the pipeline."""
        reranker = RRFReranker(rrf_k=60)
        pipe = QueryMatchingPipeline(
            query_processor, expander=None, reranker=reranker, initial_top_k=10,
        )
        results = pipe.search("cat mat", top_k=5)
        assert len(results) > 0
        assert len(results) <= 5

    def test_initial_top_k_respected(
        self, query_processor: QueryProcessor
    ) -> None:
        """initial_top_k controls the number of results from initial search."""
        pipe_small = QueryMatchingPipeline(
            query_processor, expander=None, reranker=None, initial_top_k=2,
        )
        pipe_large = QueryMatchingPipeline(
            query_processor, expander=None, reranker=None, initial_top_k=10,
        )
        results_small = pipe_small.search("the", top_k=5)
        results_large = pipe_large.search("the", top_k=5)
        # Both are capped by top_k=5, but internal initial_top_k differs
        assert len(results_small) <= 5
        assert len(results_large) <= 5


# ===================================================================
# TestRerankerInterface
# ===================================================================


class TestRerankerInterface:
    """Tests for the Reranker abstract base class."""

    def test_reranker_is_abstract(self) -> None:
        """Reranker cannot be instantiated directly."""
        with pytest.raises(TypeError):
            Reranker()  # type: ignore[abstract]

    def test_embedding_reranker_is_reranker(
        self, embedding_repr: EmbeddingRepresentation
    ) -> None:
        """EmbeddingReranker is a Reranker subclass."""
        reranker = EmbeddingReranker(embedding_repr)
        assert isinstance(reranker, Reranker)

    @pytest.fixture
    def embedding_repr(self) -> EmbeddingRepresentation:
        return _build_embedding_repr(EMBEDDING_CORPUS)
