"""Tests for the Gateway Service.

Uses monkeypatching to mock backend service calls.
"""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestGatewayService:
    """Test suite for the Gateway Service endpoints."""

    def test_health_degraded(self, app_gateway: TestClient) -> None:
        """GET /health returns degraded when backends are unavailable."""
        resp = app_gateway.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] in ("ok", "degraded")
        assert data["service"] == "gateway"
        assert "services" in data

    def test_search_refine_false(self, app_gateway: TestClient) -> None:
        """POST /search with refine=False fails (retrieval not running)."""
        resp = app_gateway.post(
            "/search",
            json={
                "query": "cat",
                "top_k": 5,
                "scorer": "bm25",
                "refine": False,
            },
        )
        assert resp.status_code == 503

    def test_search_refine_true(self, app_gateway: TestClient) -> None:
        """POST /search with refine=True fails (refinement not running)."""
        resp = app_gateway.post(
            "/search",
            json={
                "query": "cat",
                "top_k": 5,
                "scorer": "bm25",
                "refine": True,
            },
        )
        assert resp.status_code == 503

    def test_boolean_search_down(self, app_gateway: TestClient) -> None:
        """POST /boolean-search returns 503 when retrieval is down."""
        resp = app_gateway.post(
            "/boolean-search",
            json={"query": "cat AND dog"},
        )
        assert resp.status_code == 503

    def test_suggest_down(self, app_gateway: TestClient) -> None:
        """GET /suggest returns 503 when refinement is down."""
        resp = app_gateway.get("/suggest?prefix=ca")
        assert resp.status_code == 503
