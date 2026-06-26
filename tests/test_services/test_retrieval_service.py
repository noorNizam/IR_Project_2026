"""Tests for the Retrieval Service."""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestRetrievalService:
    """Test suite for the Retrieval Service endpoints."""

    def test_health(self, app_retrieval: TestClient) -> None:
        """GET /health returns ok with loaded state."""
        resp = app_retrieval.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["service"] == "retrieval"
        assert data["loaded"] is True
        assert data["doc_count"] > 0

    def test_search_bm25(self, app_retrieval: TestClient) -> None:
        """POST /search with BM25 scorer returns results."""
        resp = app_retrieval.post(
            "/search",
            json={"query": "cat", "top_k": 5, "scorer": "bm25"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["query"] == "cat"
        assert "results" in data
        assert data["total_hits"] >= 0
        for result in data["results"]:
            assert "doc_id" in result
            assert "score" in result
            assert isinstance(result["score"], float)

    def test_search_tfidf(self, app_retrieval: TestClient) -> None:
        """POST /search with TF-IDF scorer returns results."""
        resp = app_retrieval.post(
            "/search",
            json={"query": "dog", "top_k": 5, "scorer": "tfidf"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "results" in data

    def test_search_with_kwargs(self, app_retrieval: TestClient) -> None:
        """POST /search with scorer_kwargs works."""
        resp = app_retrieval.post(
            "/search",
            json={
                "query": "cat",
                "top_k": 5,
                "scorer": "bm25",
                "scorer_kwargs": {"k1": 1.2, "b": 0.8},
            },
        )
        assert resp.status_code == 200

    def test_search_unknown_scorer(self, app_retrieval: TestClient) -> None:
        """Unknown scorer returns 422."""
        resp = app_retrieval.post(
            "/search",
            json={"query": "cat", "scorer": "unknown"},
        )
        assert resp.status_code == 422

    def test_boolean_search(self, app_retrieval: TestClient) -> None:
        """POST /boolean-search returns matching doc IDs."""
        resp = app_retrieval.post(
            "/boolean-search",
            json={"query": "cat AND dog"},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "results" in data
        assert isinstance(data["results"], list)

    def test_boolean_search_simple(self, app_retrieval: TestClient) -> None:
        """Simple boolean query returns matching document IDs."""
        resp = app_retrieval.post(
            "/boolean-search",
            json={"query": "cat"},
        )
        assert resp.status_code == 200

    def test_stats(self, app_retrieval: TestClient) -> None:
        """GET /stats returns index statistics."""
        resp = app_retrieval.get("/stats")
        assert resp.status_code == 200
        data = resp.json()
        assert data["doc_count"] > 0
        assert data["term_count"] > 0
        assert data["avgdl"] > 0.0

    def test_search_empty_query(self, app_retrieval: TestClient) -> None:
        """Empty query returns 422."""
        resp = app_retrieval.post(
            "/search", json={"query": ""}
        )
        assert resp.status_code == 422

    def test_search_out_of_range_top_k(
        self, app_retrieval: TestClient
    ) -> None:
        """top_k=0 returns 422, top_k=1001 returns 422."""
        resp = app_retrieval.post(
            "/search", json={"query": "cat", "top_k": 0}
        )
        assert resp.status_code == 422

        resp = app_retrieval.post(
            "/search", json={"query": "cat", "top_k": 1001}
        )
        assert resp.status_code == 422


class TestRetrievalServiceNotLoaded:
    """Tests when the index is not loaded."""

    def test_search_503(self, app_retrieval_not_loaded: TestClient) -> None:
        """Without index, search returns 503."""
        resp = app_retrieval_not_loaded.post(
            "/search", json={"query": "cat"}
        )
        assert resp.status_code == 503

    def test_boolean_search_503(
        self, app_retrieval_not_loaded: TestClient
    ) -> None:
        """Without index, boolean-search returns 503."""
        resp = app_retrieval_not_loaded.post(
            "/boolean-search", json={"query": "cat"}
        )
        assert resp.status_code == 503

    def test_stats_503(self, app_retrieval_not_loaded: TestClient) -> None:
        """Without index, stats returns 503."""
        resp = app_retrieval_not_loaded.get("/stats")
        assert resp.status_code == 503
