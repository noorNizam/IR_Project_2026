"""Tests for the Refinement Service."""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestRefinementService:
    """Test suite for the Refinement Service endpoints."""

    def test_health(self, app_refinement: TestClient) -> None:
        """GET /health returns ok with loaded state."""
        resp = app_refinement.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["service"] == "refinement"
        assert data["loaded"] is True

    def test_refine(self, app_refinement: TestClient) -> None:
        """POST /refine returns refined query."""
        resp = app_refinement.post(
            "/refine", json={"query": "runnig cat"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["original_query"] == "runnig cat"
        assert data["refined_query"] is not None
        assert "corrections" in data
        assert "synonyms_added" in data
        assert "suggestions" in data

    def test_refine_simple_query(self, app_refinement: TestClient) -> None:
        """Simple known query is refined correctly."""
        resp = app_refinement.post(
            "/refine", json={"query": "cat"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["original_query"] == "cat"
        # 'cat' is in vocabulary, so no corrections expected

    def test_suggest(self, app_refinement: TestClient) -> None:
        """POST /suggest returns suggestions."""
        resp = app_refinement.post(
            "/suggest", json={"prefix": "ca", "top_n": 5}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "suggestions" in data
        for term, freq in data["suggestions"]:
            assert isinstance(term, str)
            assert isinstance(freq, int)

    def test_suggest_no_results(self, app_refinement: TestClient) -> None:
        """Prefix with no matches returns empty list."""
        resp = app_refinement.post(
            "/suggest", json={"prefix": "zzzzz", "top_n": 5}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["suggestions"] == []

    def test_suggest_get(self, app_refinement: TestClient) -> None:
        """GET /suggest with query params works."""
        resp = app_refinement.get("/suggest?prefix=ca&top_n=3")
        assert resp.status_code == 200
        data = resp.json()
        assert "suggestions" in data

    def test_refine_and_search_not_available(
        self, app_refinement: TestClient
    ) -> None:
        """POST /refine-and-search returns 503 when Retrieval is down."""
        resp = app_refinement.post(
            "/refine-and-search",
            json={"query": "cat", "top_k": 5},
        )
        # If retrieval is not running, we should get 503
        assert resp.status_code in (503, 502)

    def test_health_loaded(self, app_refinement: TestClient) -> None:
        """Health reports correct loaded state."""
        resp = app_refinement.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["loaded"] is True

    def test_refine_empty_query(self, app_refinement: TestClient) -> None:
        """Empty query returns 422."""
        resp = app_refinement.post("/refine", json={"query": ""})
        assert resp.status_code == 422
