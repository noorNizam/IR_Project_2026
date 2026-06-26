"""Tests for the Indexing Service."""

from __future__ import annotations

from fastapi.testclient import TestClient

from src.services.indexing_service.app import app

client = TestClient(app)


class TestIndexingService:
    """Test suite for Indexing Service endpoints."""

    def test_health_not_built(self) -> None:
        """GET /health returns not_built status initially."""
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "not_built"
        assert data["service"] == "indexing"
        assert data["loaded"] is False

    def test_status_defaults(self) -> None:
        """GET /status returns default state."""
        resp = client.get("/status")
        assert resp.status_code == 200
        data = resp.json()
        assert data["is_built"] is False
        assert data["is_building"] is False
        assert data["errors"] == []

    def test_build_index_sample(self) -> None:
        """POST /build-index with sample builds small index."""
        resp = client.post(
            "/build-index",
            json={"pipeline": "nltk", "sample_size": 10},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["stats"] is not None
        assert data["stats"]["doc_count"] == 10

    def test_health_after_build(self) -> None:
        """GET /health returns ok after index is built."""
        resp = client.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["loaded"] is True
        assert data["doc_count"] > 0

    def test_build_while_building_raises_409(self) -> None:
        """POST /build-index while building returns 409."""
        # Reset state for test
        from src.services.indexing_service.loader import get_state
        state = get_state()
        state.is_building = True

        resp = client.post(
            "/build-index",
            json={"pipeline": "nltk", "sample_size": 1},
        )
        assert resp.status_code == 409

        state.is_building = False
