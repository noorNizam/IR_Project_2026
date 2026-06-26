"""Tests for the clustering and topic modeling module (Extra Feature #15)."""

from __future__ import annotations

import pickle
import tempfile
from typing import List

import numpy as np
import pytest

from src.query_matching.clustering import (
    ClusterEngine,
    ClusterSummary,
    TopicModelEngine,
    TopicSummary,
)

# ---------------------------------------------------------------------------
# Test corpora
# ---------------------------------------------------------------------------

SHORT_CORPUS: List[str] = [
    "the cat sat on the mat",
    "the dog chased the cat",
    "the cat and the dog are friends",
    "the mat is on the floor",
    "the floor is clean and shiny",
]

FIVE_CLUSTER_CORPUS: List[str] = [
    # cluster-like topic groups
    "cat kitten feline meow purr",
    "dog puppy bark woof canine",
    "car vehicle drive road highway",
    "train railway track station locomotive",
    "plane flight airport pilot wing",
    "cat whiskers tail paws fur",
    "dog leash collar pet bone",
    "car engine tire steering wheel",
    "train passenger ticket conductor",
    "plane runway takeoff landing crew",
    "cat cat cat cat",
    "dog dog dog dog",
]

SINGLE_DOC_CORPUS: List[str] = [
    "only one document here",
]

EMPTY_CORPUS: List[str] = []


# ---------------------------------------------------------------------------
# ClusterEngine tests
# ---------------------------------------------------------------------------


class TestClusterEngineInit:
    """Test ClusterEngine initialisation."""

    def test_default_init(self) -> None:
        engine = ClusterEngine()
        assert engine.n_clusters == 10
        assert engine.representation == "tfidf"
        assert engine.is_fitted is False

    def test_custom_init(self) -> None:
        engine = ClusterEngine(n_clusters=5, representation="embedding")
        assert engine.n_clusters == 5
        assert engine.representation == "embedding"
        assert engine.is_fitted is False

    def test_invalid_n_clusters(self) -> None:
        with pytest.raises(ValueError, match="n_clusters must be >= 2"):
            ClusterEngine(n_clusters=1)

    def test_invalid_representation(self) -> None:
        with pytest.raises(
            ValueError, match="representation must be 'tfidf' or 'embedding'"
        ):
            ClusterEngine(representation="bert")


class TestClusterEngineFit:
    """Test ClusterEngine fitting."""

    def test_fit_tfidf(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        engine.fit(SHORT_CORPUS)
        assert engine.is_fitted
        assert engine.n_clusters_actual == 2
        assert engine.labels.shape[0] == len(SHORT_CORPUS)
        assert 0.0 < engine.inertia_ < 1e6

    def test_fit_tfidf_five_clusters(self) -> None:
        engine = ClusterEngine(n_clusters=5)
        engine.fit(FIVE_CLUSTER_CORPUS)
        assert engine.is_fitted
        assert engine.n_clusters_actual == 5
        assert engine.labels.shape[0] == len(FIVE_CLUSTER_CORPUS)

    def test_fit_raises_on_empty(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        with pytest.raises(ValueError, match="Empty corpus"):
            engine.fit(EMPTY_CORPUS)

    def test_repr(self) -> None:
        engine = ClusterEngine(n_clusters=3)
        engine.fit(SHORT_CORPUS)
        r = repr(engine)
        assert "ClusterEngine" in r
        assert "n_clusters=3" in r
        assert "fitted=True" in r


class TestClusterEnginePredict:
    """Test ClusterEngine.predict()."""

    def test_predict_out_of_sample(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        engine.fit(SHORT_CORPUS)
        labels = engine.predict(["a new unknown document here"])
        assert labels.shape[0] == 1
        assert 0 <= labels[0] < 2

    def test_predict_multiple(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        engine.fit(SHORT_CORPUS)
        labels = engine.predict(["cat cat", "floor floor", "unknown"])
        assert labels.shape[0] == 3
        for lbl in labels:
            assert 0 <= lbl < 2

    def test_predict_before_fit_raises(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        with pytest.raises(ValueError, match="not fitted"):
            engine.predict(["test"])


class TestClusterEngineTopTerms:
    """Test ClusterEngine.get_top_terms()."""

    def test_top_terms_shape(self) -> None:
        engine = ClusterEngine(n_clusters=2, max_features=100)
        engine.fit(SHORT_CORPUS)
        terms = engine.get_top_terms(n_terms=5)
        assert len(terms) == 2  # 2 clusters
        assert len(terms[0]) == 5  # 5 terms per cluster
        for term, weight in terms[0]:
            assert isinstance(term, str)
            assert isinstance(weight, float)

    def test_top_terms_with_embedding_names(self) -> None:
        engine = ClusterEngine(n_clusters=2, representation="tfidf")
        engine.fit(SHORT_CORPUS)
        terms = engine.get_top_terms(n_terms=3)
        for cluster_terms in terms:
            for term, _ in cluster_terms:
                assert isinstance(term, str)


class TestClusterEngineGetClusterDocs:
    """Test ClusterEngine.get_cluster_docs()."""

    def test_get_cluster_docs(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        engine.fit(SHORT_CORPUS)
        external = [f"doc_{i}" for i in range(len(SHORT_CORPUS))]
        indices = engine.get_cluster_docs(0, external)
        assert isinstance(indices, list)
        assert len(indices) > 0
        for idx in indices:
            assert 0 <= idx < len(SHORT_CORPUS)


class TestClusterEngineSummary:
    """Test ClusterEngine.summary()."""

    def test_summary_structure(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        engine.fit(SHORT_CORPUS)
        external = [f"doc_{i}" for i in range(len(SHORT_CORPUS))]
        summaries = engine.summary(external, n_terms=5, n_samples=2)
        assert len(summaries) == 2
        for s in summaries:
            assert isinstance(s, ClusterSummary)
            assert s.size > 0
            assert len(s.top_terms) == 5
            assert len(s.sample_doc_ids) <= 2


class TestClusterEngineSerialization:
    """Test ClusterEngine save/load."""

    def test_save_load_roundtrip(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        engine.fit(SHORT_CORPUS)
        labels_before = engine.labels.copy()
        with tempfile.NamedTemporaryFile(suffix=".pkl", delete=False) as f:
            path = f.name
            engine.save(path)
        loaded = ClusterEngine.load(path)
        assert loaded.is_fitted
        assert loaded.n_clusters == engine.n_clusters
        assert loaded.representation == engine.representation
        np.testing.assert_array_equal(loaded.labels, labels_before)

    def test_load_before_fit_raises(self) -> None:
        engine = ClusterEngine(n_clusters=2)
        with pytest.raises(ValueError, match="not fitted"):
            engine.save("/tmp/nonexistent.pkl")


# ---------------------------------------------------------------------------
# TopicModelEngine tests
# ---------------------------------------------------------------------------


class TestTopicModelEngineInit:
    """Test TopicModelEngine initialisation."""

    def test_default_init(self) -> None:
        tm = TopicModelEngine()
        assert tm.n_topics == 10
        assert tm.method == "lda"
        assert tm.is_fitted is False

    def test_custom_init_nmf(self) -> None:
        tm = TopicModelEngine(n_topics=5, method="nmf")
        assert tm.n_topics == 5
        assert tm.method == "nmf"

    def test_invalid_n_topics(self) -> None:
        with pytest.raises(ValueError, match="n_topics must be >= 2"):
            TopicModelEngine(n_topics=1)

    def test_invalid_method(self) -> None:
        with pytest.raises(ValueError, match="method must be 'lda' or 'nmf'"):
            TopicModelEngine(method="pca")


class TestTopicModelEngineFit:
    """Test TopicModelEngine fitting."""

    def test_fit_lda(self) -> None:
        tm = TopicModelEngine(n_topics=2, method="lda")
        tm.fit(FIVE_CLUSTER_CORPUS)
        assert tm.is_fitted

    def test_fit_nmf(self) -> None:
        tm = TopicModelEngine(n_topics=2, method="nmf")
        tm.fit(FIVE_CLUSTER_CORPUS)
        assert tm.is_fitted

    def test_fit_raises_on_empty(self) -> None:
        tm = TopicModelEngine(n_topics=2)
        with pytest.raises(ValueError, match="Empty corpus"):
            tm.fit(EMPTY_CORPUS)


class TestTopicModelEngineTransform:
    """Test TopicModelEngine.transform()."""

    def test_transform_shape(self) -> None:
        tm = TopicModelEngine(n_topics=3, method="lda")
        tm.fit(FIVE_CLUSTER_CORPUS)
        dist = tm.transform(["cat cat cat", "dog dog dog"])
        assert dist.shape == (2, 3)
        # Row sums should be ~1.0 (topic proportions)
        row_sums = dist.sum(axis=1)
        assert np.allclose(row_sums, 1.0, atol=0.1)


class TestTopicModelEngineGetTopics:
    """Test TopicModelEngine.get_topics()."""

    def test_get_topics_structure(self) -> None:
        tm = TopicModelEngine(n_topics=2, method="nmf")
        tm.fit(FIVE_CLUSTER_CORPUS)
        topics = tm.get_topics(n_terms=5)
        assert len(topics) == 2
        for t in topics:
            assert isinstance(t, TopicSummary)
            assert len(t.top_terms) == 5
            for term, weight in t.top_terms:
                assert isinstance(term, str)
                assert isinstance(weight, float)
