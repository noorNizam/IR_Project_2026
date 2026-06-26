"""Tests for the Evaluation Service."""

from __future__ import annotations

from fastapi.testclient import TestClient


class TestEvaluationService:
    """Test suite for the Evaluation Service endpoints."""

    def test_health(self, app_evaluation: TestClient) -> None:
        """GET /health returns ok with loaded state."""
        resp = app_evaluation.get("/health")
        assert resp.status_code == 200
        data = resp.json()
        assert data["status"] == "ok"
        assert data["service"] == "evaluation"
        assert data["queries_loaded"] is True
        assert data["qrels_loaded"] is True
        assert data["num_queries"] > 0

    def test_evaluate(self, app_evaluation: TestClient) -> None:
        """POST /evaluate returns metrics."""
        # Build a dummy results dict using actual query IDs from the dataset
        # We get query IDs from the health check
        health = app_evaluation.get("/health")
        num_q = health.json()["num_queries"]
        results = {
            "1": [("1", 0.9), ("2", 0.8)],
        }
        resp = app_evaluation.post(
            "/evaluate",
            json={"results": results, "ks": [5, 10]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "metrics" in data
        assert "MAP" in data["metrics"]
        assert "P@5" in data["metrics"]
        assert "P@10" in data["metrics"]
        assert "num_queries" in data["metrics"]

    def test_evaluate_with_multiple_queries(
        self, app_evaluation: TestClient
    ) -> None:
        """Multiple queries are evaluated correctly."""
        results = {
            "1": [("1", 0.9), ("2", 0.8)],
            "2": [("3", 0.7), ("4", 0.6)],
        }
        resp = app_evaluation.post(
            "/evaluate",
            json={"results": results, "ks": [5]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metrics"]["num_queries"] == 2.0

    def test_compare(self, app_evaluation: TestClient) -> None:
        """POST /compare returns metrics for multiple runs."""
        runs = {
            "run_a": {
                "1": [("1", 0.9), ("2", 0.8)],
            },
            "run_b": {
                "1": [("2", 0.8), ("1", 0.7)],
            },
        }
        resp = app_evaluation.post(
            "/compare",
            json={"runs": runs},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert "metrics" in data
        assert "run_a" in data["metrics"]
        assert "run_b" in data["metrics"]

    def test_evaluate_empty_results(
        self, app_evaluation: TestClient
    ) -> None:
        """Empty results dict returns metrics with num_queries=0."""
        resp = app_evaluation.post(
            "/evaluate",
            json={"results": {}, "ks": [5]},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["metrics"]["num_queries"] == 0.0

    def test_compare_single_run(self, app_evaluation: TestClient) -> None:
        """Compare with a single run works."""
        runs = {
            "single_run": {
                "1": [("1", 0.9)],
            },
        }
        resp = app_evaluation.post(
            "/compare",
            json={"runs": runs},
        )
        assert resp.status_code == 200
