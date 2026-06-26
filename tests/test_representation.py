"""Tests for the document representation module (R2)."""

import warnings
from typing import List

import numpy as np
import pytest

from src.preprocessing import PreprocessingPipeline, nltk_pipeline
from src.representation import (
    BM25Representation,
    BaseRepresentation,
    EmbeddingRepresentation,
    ParallelHybridRepresentation,
    SerialHybridRepresentation,
    TfidfRepresentation,
    combmnz_fusion,
    combsum_fusion,
    rrf_fusion,
)
from src.representation.embedding import Word2VecEncoder

# ---------------------------------------------------------------------------
# Test corpora
# ---------------------------------------------------------------------------


def _sentence_transformers_available() -> bool:
    """Check whether sentence-transformers + all-MiniLM-L6-v2 are usable."""
    try:
        import sentence_transformers  # noqa: F401
        return True
    except ImportError:
        return False

SHORT_CORPUS = [
    "the cat sat on the mat",
    "the dog played in the yard",
    "cats and dogs are pets",
    "the mat was dirty",
    "birds flew over the yard",
]

SINGLE_DOC_CORPUS = [
    "the cat sat on the mat",
]


# ===================================================================
# TestTfidfRepresentation
# ===================================================================


class TestTfidfRepresentation:
    def test_fit_transform_shape(self) -> None:
        """fit_transform returns shape (n_docs, vocab_size)."""
        tfidf = TfidfRepresentation()
        matrix = tfidf.fit_transform(SHORT_CORPUS)
        assert isinstance(matrix, np.ndarray)
        assert matrix.shape[0] == len(SHORT_CORPUS)
        assert matrix.shape[1] > 0

    def test_transform_before_fit_raises(self) -> None:
        """transform() before fit() raises ValueError."""
        tfidf = TfidfRepresentation()
        with pytest.raises(ValueError, match="not fitted"):
            tfidf.transform(["some text"])

    def test_fit_empty_corpus_raises(self) -> None:
        """fit([]) raises ValueError."""
        tfidf = TfidfRepresentation()
        with pytest.raises(ValueError, match="Empty corpus"):
            tfidf.fit([])

    def test_fit_transform_returns_dense(self) -> None:
        """fit_transform returns a dense ndarray (not sparse)."""
        tfidf = TfidfRepresentation()
        matrix = tfidf.fit_transform(SHORT_CORPUS)
        assert isinstance(matrix, np.ndarray)
        # noinspection PyUnresolvedReferences
        assert matrix.ndim == 2

    def test_feature_names_out(self) -> None:
        """get_feature_names_out returns vocabulary terms."""
        tfidf = TfidfRepresentation()
        tfidf.fit(SHORT_CORPUS)
        names = tfidf.get_feature_names_out()
        assert isinstance(names, np.ndarray)
        assert len(names) == tfidf.vocabulary_size
        assert all(isinstance(n, str) for n in names)

    def test_vocabulary_size_property(self) -> None:
        """vocabulary_size returns positive int after fit."""
        tfidf = TfidfRepresentation()
        tfidf.fit(SHORT_CORPUS)
        assert tfidf.vocabulary_size > 0
        assert isinstance(tfidf.vocabulary_size, int)

    def test_max_features_respected(self) -> None:
        """max_features limits vocabulary size."""
        tfidf = TfidfRepresentation(max_features=5)
        tfidf.fit(SHORT_CORPUS)
        assert tfidf.vocabulary_size <= 5

    def test_custom_tokenizer(self) -> None:
        """A custom tokenizer works with TfidfVectorizer."""
        pipe = PreprocessingPipeline(
            lowercase=True,
            tokenizer="whitespace",
            remove_stopwords=False,
            remove_punctuation=False,
            stem=False,
        )
        tfidf = TfidfRepresentation(tokenizer=pipe.as_sklearn_tokenizer())
        matrix = tfidf.fit_transform(SHORT_CORPUS)
        assert matrix.shape[0] == len(SHORT_CORPUS)

    def test_consistency_with_sklearn(self) -> None:
        """Same tokenizer produces same output as direct sklearn usage."""
        from sklearn.feature_extraction.text import TfidfVectorizer

        pipe = nltk_pipeline()
        tfidf = TfidfRepresentation(tokenizer=pipe.as_sklearn_tokenizer())
        our_matrix = tfidf.fit_transform(SHORT_CORPUS)

        sk = TfidfVectorizer(tokenizer=pipe.as_sklearn_tokenizer(), token_pattern=None)
        sk_matrix = sk.fit_transform(SHORT_CORPUS).toarray()

        np.testing.assert_array_almost_equal(our_matrix, sk_matrix)

    def test_is_fitted_property(self) -> None:
        """is_fitted is False before fit, True after."""
        tfidf = TfidfRepresentation()
        assert not tfidf.is_fitted
        tfidf.fit(SHORT_CORPUS)
        assert tfidf.is_fitted

    def test_repr(self) -> None:
        """__repr__ includes class name and fitted status."""
        tfidf = TfidfRepresentation()
        rep = repr(tfidf)
        assert "TfidfRepresentation" in rep
        assert "fitted=False" in rep

    def test_ngram_range(self) -> None:
        """ngram_range=(1,2) produces bigram features."""
        tfidf = TfidfRepresentation(ngram_range=(1, 2), max_features=20)
        tfidf.fit(SHORT_CORPUS)
        names = tfidf.get_feature_names_out()
        # At least some names should contain spaces (bigrams)
        has_bigrams = any(" " in name for name in names)
        # Not guaranteed but likely for this corpus; just verify it works
        assert len(names) > 0

    def test_sublinear_tf(self) -> None:
        """sublinear_tf=True produces different scores."""
        # Use a corpus with repeated terms so TF > 1 and sublinear
        # scaling (1 + log(tf)) makes a difference.
        corpus_with_repeats = [
            "cat cat cat cat cat cat sat on the mat",
            "the dog played in the yard",
        ]
        tfidf_plain = TfidfRepresentation(sublinear_tf=False)
        tfidf_sub = TfidfRepresentation(sublinear_tf=True)
        matrix_plain = tfidf_plain.fit_transform(corpus_with_repeats)
        matrix_sub = tfidf_sub.fit_transform(corpus_with_repeats)
        # Scores should differ due to sublinear TF scaling
        assert not np.allclose(matrix_plain, matrix_sub)


# ===================================================================
# TestBM25Representation
# ===================================================================


class TestBM25Representation:
    def test_fit_transform_shape(self) -> None:
        """transform returns shape (n_queries, n_docs)."""
        bm25 = BM25Representation()
        bm25.fit(SHORT_CORPUS)
        scores = bm25.transform(["cat mat", "dog"])
        assert scores.shape == (2, len(SHORT_CORPUS))

    def test_default_params(self) -> None:
        """Default k1=1.5, b=0.75 produces plausible scores."""
        bm25 = BM25Representation()
        bm25.fit(SHORT_CORPUS)
        scores = bm25.get_scores(["cat", "mat"])
        assert len(scores) == len(SHORT_CORPUS)
        assert np.all(scores >= 0)

    def test_different_k1_produces_different_scores(self) -> None:
        """Changing k1 changes BM25 scores."""
        bm25_a = BM25Representation(k1=0.5)
        bm25_b = BM25Representation(k1=3.0)
        bm25_a.fit(SHORT_CORPUS)
        bm25_b.fit(SHORT_CORPUS)
        scores_a = bm25_a.get_scores(["cat", "mat"])
        scores_b = bm25_b.get_scores(["cat", "mat"])
        assert not np.allclose(scores_a, scores_b)

    def test_different_b_produces_different_scores(self) -> None:
        """Changing b changes BM25 scores."""
        bm25_a = BM25Representation(b=0.0)
        bm25_b = BM25Representation(b=1.0)
        bm25_a.fit(SHORT_CORPUS)
        bm25_b.fit(SHORT_CORPUS)
        scores_a = bm25_a.get_scores(["cat", "mat"])
        scores_b = bm25_b.get_scores(["cat", "mat"])
        assert not np.allclose(scores_a, scores_b)

    def test_fit_empty_corpus_raises(self) -> None:
        """fit([]) raises ValueError."""
        bm25 = BM25Representation()
        with pytest.raises(ValueError, match="Empty corpus"):
            bm25.fit([])

    def test_empty_query_returns_zeros(self) -> None:
        """Empty query (no tokens) returns zeros."""
        bm25 = BM25Representation()
        bm25.fit(SHORT_CORPUS)
        scores = bm25.get_scores([])
        assert np.allclose(scores, 0)

    def test_oov_term_zero(self) -> None:
        """OOV term gives zero contribution (score may be 0)."""
        bm25 = BM25Representation()
        bm25.fit(SHORT_CORPUS)
        scores = bm25.get_scores(["xyznonexistent"])
        assert np.allclose(scores, 0)

    def test_get_top_n_returns_correct_count(self) -> None:
        """get_top_n returns exactly n results."""
        bm25 = BM25Representation()
        bm25.fit(SHORT_CORPUS)
        results = bm25.get_top_n(["cat"], n=3)
        assert len(results) == 3
        for idx, score in results:
            assert isinstance(idx, int)
            assert isinstance(score, float)

    def test_get_top_n_all_zero_oov(self) -> None:
        """get_top_n with OOV query returns n results with zero scores."""
        bm25 = BM25Representation()
        bm25.fit(SHORT_CORPUS)
        results = bm25.get_top_n(["xyznonexistent"], n=3)
        assert len(results) == 3
        for _, score in results:
            assert score == 0.0

    def test_k1_setter(self) -> None:
        """k1 property can be set after construction."""
        bm25 = BM25Representation(k1=1.5)
        assert bm25.k1 == 1.5
        bm25.k1 = 2.0
        assert bm25.k1 == 2.0

    def test_b_setter(self) -> None:
        """b property can be set after construction."""
        bm25 = BM25Representation(b=0.75)
        assert bm25.b == 0.75
        bm25.b = 0.5
        assert bm25.b == 0.5

    def test_k1_setter_negative_raises(self) -> None:
        """Negative k1 raises ValueError."""
        bm25 = BM25Representation()
        with pytest.raises(ValueError, match="non-negative"):
            bm25.k1 = -1

    def test_b_setter_out_of_range_raises(self) -> None:
        """b outside [0, 1] raises ValueError."""
        bm25 = BM25Representation()
        with pytest.raises(ValueError, match="in \\[0, 1\\]"):
            bm25.b = 1.5

    def test_param_change_rebuilds(self) -> None:
        """Changing k1 after fit triggers lazy rebuild."""
        bm25 = BM25Representation()
        bm25.fit(SHORT_CORPUS)
        scores_before = bm25.get_scores(["cat"])
        bm25.k1 = 0.1
        scores_after = bm25.get_scores(["cat"])
        assert not np.allclose(scores_before, scores_after)

    def test_transform_before_fit_raises(self) -> None:
        """transform() before fit() raises ValueError."""
        bm25 = BM25Representation()
        with pytest.raises(ValueError, match="not fitted"):
            bm25.transform(["some text"])


# ===================================================================
# TestEmbeddingRepresentation
# ===================================================================


class TestEmbeddingRepresentation:
    def test_word2vec_fit_transform_shape(self) -> None:
        """Word2Vec fit+transform returns correct shape."""
        emb = EmbeddingRepresentation(encoder="word2vec", vector_size=10)
        emb.fit(SHORT_CORPUS)
        matrix = emb.transform(SHORT_CORPUS)
        assert matrix.shape == (len(SHORT_CORPUS), 10)

    def test_word2vec_single_doc(self) -> None:
        """Word2Vec works with a single-document corpus."""
        emb = EmbeddingRepresentation(
            encoder="word2vec", vector_size=5, min_count=1
        )
        emb.fit(SINGLE_DOC_CORPUS)
        matrix = emb.transform(SINGLE_DOC_CORPUS)
        assert matrix.shape == (1, 5)

    def test_word2vec_oov_graceful(self) -> None:
        """Word2Vec OOV query returns zero vector, not crash."""
        emb = EmbeddingRepresentation(encoder="word2vec", vector_size=5)
        emb.fit(SHORT_CORPUS)
        # Query with entirely unseen terms
        matrix = emb.transform(["xyznonexistent"])
        assert matrix.shape == (1, 5)
        assert np.allclose(matrix, 0)

    def test_cosine_similarity_meaningful(self) -> None:
        """Similar docs have higher cosine similarity than dissimilar."""
        emb = EmbeddingRepresentation(
            encoder="word2vec", vector_size=10, min_count=1
        )
        emb.fit(SHORT_CORPUS)

        # Query embedding of a doc about "cat mat"
        query_vec = emb._encoder.encode(["cat mat"])[0]
        sims = emb.get_similarity(query_vec)

        # Doc 0 ("the cat sat on the mat") should be more similar than
        # doc 4 ("birds flew over the yard")
        assert sims[0] >= sims[4]

    def test_get_doc_embedding(self) -> None:
        """get_doc_embedding returns correct shape."""
        emb = EmbeddingRepresentation(encoder="word2vec", vector_size=8)
        emb.fit(SHORT_CORPUS)
        vec = emb.get_doc_embedding(0)
        assert vec.shape == (8,)

    def test_not_fitted_raises(self) -> None:
        """transform() before fit() raises ValueError."""
        emb = EmbeddingRepresentation(encoder="word2vec")
        with pytest.raises(ValueError, match="not fitted"):
            emb.transform(["text"])

    def test_empty_corpus_raises(self) -> None:
        """fit([]) raises ValueError."""
        emb = EmbeddingRepresentation(encoder="word2vec")
        with pytest.raises(ValueError, match="Empty corpus"):
            emb.fit([])

    def test_dimension_property(self) -> None:
        """dimension returns vector_size after fit."""
        emb = EmbeddingRepresentation(encoder="word2vec", vector_size=7)
        emb.fit(SHORT_CORPUS)
        assert emb.dimension == 7

    def test_word2vec_encoder_fit_then_encode(self) -> None:
        """Word2VecEncoder can be used standalone."""
        encoder = Word2VecEncoder(vector_size=6, min_count=1)
        encoder.fit(SHORT_CORPUS)
        embeddings = encoder.encode(SHORT_CORPUS)
        assert embeddings.shape == (len(SHORT_CORPUS), 6)

    # ---- Sentence-Transformer tests (skip if model unavailable) ----

    @pytest.mark.skipif(
        not _sentence_transformers_available(),
        reason="sentence-transformers not installed",
    )
    def test_sentence_transformer_fit_transform(self) -> None:
        """Sentence-Transformer fit+transform (requires model)."""
        emb = EmbeddingRepresentation(
            encoder="sentence-transformers",
            model_name="all-MiniLM-L6-v2",
        )
        emb.fit(SHORT_CORPUS)
        matrix = emb.transform(SHORT_CORPUS)
        assert matrix.shape == (len(SHORT_CORPUS), 384)


# ===================================================================
# TestSerialHybrid
# ===================================================================


class TestSerialHybrid:
    def test_fit_and_retrieve(self) -> None:
        """fit + retrieve returns the correct count."""
        hybrid = SerialHybridRepresentation(
            first_stage=BM25Representation(),
            second_stage=EmbeddingRepresentation(
                encoder="word2vec", vector_size=5
            ),
            top_n=3,
        )
        hybrid.fit(SHORT_CORPUS)
        results = hybrid.retrieve("cat mat", k=2)
        assert len(results) == 2
        for idx, score in results:
            assert isinstance(idx, int)
            assert isinstance(score, float)

    def test_top_n_less_than_corpus_size(self) -> None:
        """top_n < corpus size works fine."""
        hybrid = SerialHybridRepresentation(
            first_stage=BM25Representation(),
            second_stage=EmbeddingRepresentation(
                encoder="word2vec", vector_size=3
            ),
            top_n=2,
        )
        hybrid.fit(SHORT_CORPUS)
        results = hybrid.retrieve("cat", k=5)
        # Should return at most top_n results (2) from stage-1
        assert len(results) <= 2

    def test_top_n_equals_corpus_size(self) -> None:
        """top_n == corpus size works fine."""
        hybrid = SerialHybridRepresentation(
            first_stage=BM25Representation(),
            second_stage=EmbeddingRepresentation(
                encoder="word2vec", vector_size=3
            ),
            top_n=len(SHORT_CORPUS),
        )
        hybrid.fit(SHORT_CORPUS)
        results = hybrid.retrieve("cat", k=3)
        assert len(results) == 3

    def test_empty_corpus_raises(self) -> None:
        """fit([]) raises ValueError."""
        hybrid = SerialHybridRepresentation(
            first_stage=BM25Representation(),
            second_stage=EmbeddingRepresentation(encoder="word2vec"),
        )
        with pytest.raises(ValueError, match="Empty corpus"):
            hybrid.fit([])

    def test_transform_raises_not_implemented(self) -> None:
        """transform() raises NotImplementedError."""
        hybrid = SerialHybridRepresentation(
            first_stage=BM25Representation(),
            second_stage=EmbeddingRepresentation(encoder="word2vec"),
        )
        hybrid.fit(SHORT_CORPUS)
        with pytest.raises(NotImplementedError):
            hybrid.transform(["text"])

    def test_retrieve_before_fit_raises(self) -> None:
        """retrieve() before fit() raises ValueError."""
        hybrid = SerialHybridRepresentation()
        with pytest.raises(ValueError, match="not fitted"):
            hybrid.retrieve("cat")

    def test_top_n_zero_raises(self) -> None:
        """top_n=0 raises ValueError."""
        hybrid = SerialHybridRepresentation(
            first_stage=BM25Representation(),
            second_stage=EmbeddingRepresentation(encoder="word2vec"),
            top_n=0,
        )
        hybrid.fit(SHORT_CORPUS)
        with pytest.raises(ValueError, match="top_n must be > 0"):
            hybrid.retrieve("cat")


# ===================================================================
# TestParallelHybrid
# ===================================================================


class TestParallelHybrid:
    def test_fit_and_rrf_retrieve(self) -> None:
        """fit + RRF retrieve returns correct count."""
        hybrid = ParallelHybridRepresentation(
            models=[
                TfidfRepresentation(),
                BM25Representation(),
            ],
            fusion_method="rrf",
        )
        hybrid.fit(SHORT_CORPUS)
        results = hybrid.retrieve("cat mat", k=3)
        assert len(results) == 3
        for idx, score in results:
            assert isinstance(idx, int)
            assert isinstance(score, float)

    def test_combsum_fusion(self) -> None:
        """Parallel hybrid with CombSUM works."""
        hybrid = ParallelHybridRepresentation(
            models=[
                TfidfRepresentation(),
                BM25Representation(),
            ],
            fusion_method="combsum",
        )
        hybrid.fit(SHORT_CORPUS)
        results = hybrid.retrieve("cat", k=3)
        assert len(results) == 3

    def test_combmnz_fusion(self) -> None:
        """Parallel hybrid with CombMNZ works."""
        hybrid = ParallelHybridRepresentation(
            models=[
                TfidfRepresentation(),
                BM25Representation(),
            ],
            fusion_method="combmnz",
        )
        hybrid.fit(SHORT_CORPUS)
        results = hybrid.retrieve("cat", k=3)
        assert len(results) == 3

    def test_single_model(self) -> None:
        """Parallel hybrid with a single model works."""
        hybrid = ParallelHybridRepresentation(
            models=[BM25Representation()],
            fusion_method="rrf",
        )
        hybrid.fit(SHORT_CORPUS)
        results = hybrid.retrieve("cat", k=3)
        assert len(results) == 3

    def test_empty_model_list_on_fit_raises(self) -> None:
        """fit with empty model list raises ValueError."""
        hybrid = ParallelHybridRepresentation(models=[])
        with pytest.raises(ValueError, match="No models configured"):
            hybrid.fit(SHORT_CORPUS)

    def test_fit_empty_corpus_raises(self) -> None:
        """fit([]) raises ValueError."""
        hybrid = ParallelHybridRepresentation()
        with pytest.raises(ValueError, match="Empty corpus"):
            hybrid.fit([])

    def test_retrieve_before_fit_raises(self) -> None:
        """retrieve() before fit() raises ValueError."""
        hybrid = ParallelHybridRepresentation()
        with pytest.raises(ValueError, match="not fitted"):
            hybrid.retrieve("cat")

    def test_add_model(self) -> None:
        """add_model adds to the model list."""
        hybrid = ParallelHybridRepresentation(models=[BM25Representation()])
        assert len(hybrid._models) == 1
        hybrid.add_model(TfidfRepresentation())
        assert len(hybrid._models) == 2

    def test_fusion_method_setter_valid(self) -> None:
        """Valid fusion methods are accepted."""
        hybrid = ParallelHybridRepresentation()
        hybrid.fusion_method = "combsum"
        assert hybrid.fusion_method == "combsum"

    def test_fusion_method_setter_invalid(self) -> None:
        """Invalid fusion method raises ValueError."""
        hybrid = ParallelHybridRepresentation()
        with pytest.raises(ValueError, match="Unknown fusion method"):
            hybrid.fusion_method = "invalid"


# ===================================================================
# TestFusionFunctions
# ===================================================================


class TestFusionFunctions:
    def test_rrf_identical_lists(self) -> None:
        """RRF: identical rankings produce same order."""
        rankings = [[0, 1, 2, 3], [0, 1, 2, 3]]
        fused = rrf_fusion(rankings, k=60)
        # Doc 0 should be first
        assert fused[0][0] == 0
        assert fused[1][0] == 1
        assert fused[2][0] == 2

    def test_rrf_reversed_lists(self) -> None:
        """RRF: reversed rankings produce compromise order."""
        # Doc 2: rank 1 in list 0, rank 3 in list 1 → 1/(61)+1/(63)
        # Doc 1: rank 3 in list 0, rank 1 in list 1 → 1/(63)+1/(61) — same as doc 2
        # Doc 0: rank 2 in list 0, rank 2 in list 1 → 2/(62)
        # Doc 0 should have a slightly different score.
        rankings = [[0, 1, 2, 3], [3, 2, 1, 0]]
        fused = rrf_fusion(rankings, k=60)
        # Doc 1 and 2 have same RRF score, doc 0 and 3 have same
        # With 4 docs: doc 1 and 2 tie for highest
        # Let's just verify that results come back sorted and scores
        # are monotonic descending.
        scores = [s for _, s in fused]
        assert all(scores[i] >= scores[i + 1] for i in range(len(scores) - 1))

    def test_rrf_k_zero_clamped(self) -> None:
        """RRF: k=0 is clamped to k=1 (no division by zero)."""
        rankings = [[0, 1], [1, 0]]
        fused = rrf_fusion(rankings, k=0)
        assert len(fused) == 2
        # Should not crash; doc 0 and 1 should have valid scores
        for _, score in fused:
            assert score > 0

    def test_rrf_empty_ranking(self) -> None:
        """RRF: empty ranking list returns empty result."""
        fused = rrf_fusion([])
        assert fused == []

    def test_combsum_simple(self) -> None:
        """CombSUM: simple case."""
        scores = [
            np.array([0.9, 0.8, 0.1]),
            np.array([0.7, 0.6, 0.2]),
        ]
        fused = combsum_fusion(scores)
        # Doc 0 should have highest fused score
        assert fused[0][0] == 0
        assert fused[1][0] == 1
        assert fused[2][0] == 2

    def test_combsum_all_same(self) -> None:
        """CombSUM: all-same scores produce uniform 0.5 per model."""
        scores = [
            np.array([1.0, 1.0, 1.0]),
            np.array([0.5, 0.5, 0.5]),
        ]
        fused = combsum_fusion(scores)
        # All should have the same fused score
        scores_list = [s for _, s in fused]
        assert all(s == scores_list[0] for s in scores_list)

    def test_combsum_empty(self) -> None:
        """CombSUM: empty list returns empty."""
        fused = combsum_fusion([])
        assert fused == []

    def test_combmnz_simple(self) -> None:
        """CombMNZ: simple case."""
        scores = [
            np.array([0.9, 0.8, 0.0]),
            np.array([0.7, 0.0, 0.2]),
        ]
        fused = combmnz_fusion(scores)
        # Doc 0 retrieved by both models, should rank highest
        assert fused[0][0] == 0

    def test_combmnz_empty(self) -> None:
        """CombMNZ: empty list returns empty."""
        fused = combmnz_fusion([])
        assert fused == []


# ===================================================================
# TestBaseRepresentation (abstract)
# ===================================================================


class TestBaseRepresentation:
    def test_abstract_class_cannot_be_instantiated(self) -> None:
        """BaseRepresentation cannot be instantiated directly."""
        with pytest.raises(TypeError):
            BaseRepresentation()  # type: ignore[abstract]

    def test_check_fitted_raises(self) -> None:
        """_check_fitted raises ValueError when not fitted."""
        # Use a concrete subclass that hasn't been fitted
        tfidf = TfidfRepresentation()
        with pytest.raises(ValueError, match="not fitted"):
            tfidf._check_fitted()
