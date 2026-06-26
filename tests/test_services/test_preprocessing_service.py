"""Tests for the Preprocessing Service."""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestPreprocessingService:
    """Test suite for the Preprocessing Service endpoints."""

    def test_health(self, app_preprocessing: TestClient) -> None:
        """GET /health returns ok status."""
        resp = app_preprocessing.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["service"] == "preprocessing"

    def test_tokenize_default(self, app_preprocessing: TestClient) -> None:
        """POST /tokenize with default pipeline."""
        resp = app_preprocessing.post(
            "/tokenize", json={"text": "Hello World"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "tokens" in data
        assert isinstance(data["tokens"], list)
        assert data["pipeline"] == "bm25"
        assert data["token_count"] > 0

    def test_tokenize_all_pipelines(
        self, app_preprocessing: TestClient
    ) -> None:
        """All known pipelines work."""
        for pipe in ("bm25", "default", "lemmatizing", "minimal"):
            resp = app_preprocessing.post(
                "/tokenize",
                json={"text": "Running cats quickly", "pipeline": pipe},
            )
            assert resp.status_code == 200, f"Pipeline {pipe} failed"
            data = resp.json()
            assert data["pipeline"] == pipe
            assert len(data["tokens"]) > 0

    def test_tokenize_unknown_pipeline(
        self, app_preprocessing: TestClient
    ) -> None:
        """Unknown pipeline returns 422 (Pydantic validation error)."""
        resp = app_preprocessing.post(
            "/tokenize",
            json={"text": "hello", "pipeline": "unknown"},
        )
        # Pydantic pattern validation rejects unknown pipeline names
        assert resp.status_code == 422

    def test_process(self, app_preprocessing: TestClient) -> None:
        """POST /process returns tokens and pipeline."""
        resp = app_preprocessing.post(
            "/process", json={"text": "Hello World"}
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "tokens" in data
        assert data["pipeline"] == "bm25"

    def test_process_batch(self, app_preprocessing: TestClient) -> None:
        """POST /process-batch returns list of token lists."""
        resp = app_preprocessing.post(
            "/process-batch",
            json={"texts": ["first text", "second text"]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert len(data["results"]) == 2
        assert data["pipeline"] == "bm25"
        for tokens in data["results"]:
            assert isinstance(tokens, list)

    def test_tokenize_empty_text(self, app_preprocessing: TestClient) -> None:
        """Empty text returns 422 validation error."""
        resp = app_preprocessing.post(
            "/tokenize", json={"text": ""}
        )
        assert resp.status_code == 422

    def test_process_empty_batch(self, app_preprocessing: TestClient) -> None:
        """Empty batch list returns 422."""
        resp = app_preprocessing.post(
            "/process-batch", json={"texts": []}
        )
        assert resp.status_code == 422
