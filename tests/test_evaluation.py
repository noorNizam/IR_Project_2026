"""Tests for the evaluation metrics module (R3)."""

from typing import Dict, List, Set

import numpy as np
import pandas as pd
import pytest

from src.evaluation import (
    average_precision,
    evaluate_all,
    map_score,
    mean_ndcg_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)


# ===================================================================
# Test precision_at_k
# ===================================================================


class TestPrecisionAtK:
    def test_perfect_precision(self) -> None:
        """All retrieved docs are relevant."""
        retrieved = [0, 1, 2, 3, 4]
        relevant = {0, 1, 2}
        assert precision_at_k(retrieved, relevant, k=3) == 1.0

    def test_partial_precision(self) -> None:
        """2 out of 5 retrieved are relevant."""
        retrieved = [0, 5, 1, 6, 7]
        relevant = {0, 1, 2}
        assert precision_at_k(retrieved, relevant, k=5) == 0.4

    def test_zero_precision(self) -> None:
        """No relevant docs retrieved."""
        retrieved = [3, 4, 5]
        relevant = {0, 1, 2}
        assert precision_at_k(retrieved, relevant, k=3) == 0.0

    def test_k_larger_than_retrieved(self) -> None:
        """k > len(retrieved) uses len(retrieved) as denominator."""
        retrieved = [0, 1]
        relevant = {0}
        assert precision_at_k(retrieved, relevant, k=10) == 0.5

    def test_k_zero(self) -> None:
        """k=0 returns 0.0."""
        retrieved = [0, 1]
        relevant = {0}
        assert precision_at_k(retrieved, relevant, k=0) == 0.0

    def test_empty_retrieved(self) -> None:
        """Empty retrieved list returns 0.0."""
        assert precision_at_k([], {1}, k=5) == 0.0


# ===================================================================
# Test recall_at_k
# ===================================================================


class TestRecallAtK:
    def test_full_recall(self) -> None:
        """All relevant docs are in top-k."""
        retrieved = [0, 1, 2, 3, 4]
        relevant = {0, 2}
        assert recall_at_k(retrieved, relevant, k=5, total_relevant=2) == 1.0

    def test_partial_recall(self) -> None:
        """1 out of 3 relevant docs in top-5."""
        retrieved = [0, 5, 6, 7, 8]
        relevant = {0, 1, 2}
        assert (
            recall_at_k(retrieved, relevant, k=5, total_relevant=3)
            == 1.0 / 3.0
        )

    def test_zero_recall(self) -> None:
        """No relevant docs retrieved."""
        retrieved = [3, 4, 5]
        relevant = {0, 1, 2}
        assert recall_at_k(retrieved, relevant, k=3, total_relevant=2) == 0.0

    def test_k_zero(self) -> None:
        """k=0 returns 0.0."""
        retrieved = [0, 1]
        relevant = {0}
        assert recall_at_k(retrieved, relevant, k=0, total_relevant=1) == 0.0

    def test_zero_total_relevant(self) -> None:
        """total_relevant=0 returns 0.0."""
        retrieved = [0, 1]
        assert recall_at_k(retrieved, set(), k=5, total_relevant=0) == 0.0


# ===================================================================
# Test average_precision
# ===================================================================


class TestAveragePrecision:
    def test_standard_ap(self) -> None:
        """Standard AP computation.

        Relevant at ranks 1, 3, 5:
        P@1 = 1/1, P@3 = 2/3, P@5 = 3/5
        AP = (1 + 2/3 + 3/5) / 3 = (1 + 0.6667 + 0.6) / 3 = 0.7556
        """
        retrieved = [0, 5, 1, 6, 2]
        relevant = {0, 1, 2}
        ap = average_precision(retrieved, relevant)
        expected = (1.0 + 2.0 / 3.0 + 3.0 / 5.0) / 3.0
        assert abs(ap - expected) < 1e-6

    def test_all_relevant(self) -> None:
        """All retrieved docs are relevant."""
        retrieved = [0, 1, 2]
        relevant = {0, 1, 2}
        ap = average_precision(retrieved, relevant)
        assert abs(ap - 1.0) < 1e-6

    def test_no_relevant_retrieved(self) -> None:
        """No relevant docs in retrieved list."""
        retrieved = [3, 4, 5]
        relevant = {0, 1, 2}
        assert average_precision(retrieved, relevant) == 0.0

    def test_empty_retrieved(self) -> None:
        """Empty retrieved list returns 0.0."""
        assert average_precision([], {0, 1}) == 0.0

    def test_empty_relevant(self) -> None:
        """Empty relevant set returns 0.0."""
        assert average_precision([0, 1], set()) == 0.0


# ===================================================================
# Test map_score
# ===================================================================


class TestMapScore:
    def test_single_query(self) -> None:
        """MAP for a single query equals its AP."""
        results = {"q1": [0, 1, 2, 3, 4]}
        qrels = {"q1": {0, 2, 4}}
        ap = average_precision([0, 1, 2, 3, 4], {0, 2, 4})
        assert abs(map_score(results, qrels) - ap) < 1e-6

    def test_multiple_queries(self) -> None:
        """MAP is the mean of per-query APs."""
        results = {
            "q1": [0, 1, 2],
            "q2": [0, 1, 2],
        }
        qrels = {
            "q1": {0, 1},
            "q2": {2},
        }
        ap1 = average_precision([0, 1, 2], {0, 1})
        ap2 = average_precision([0, 1, 2], {2})
        expected = (ap1 + ap2) / 2.0
        assert abs(map_score(results, qrels) - expected) < 1e-6

    def test_empty_results(self) -> None:
        """Empty results dict returns 0.0."""
        assert map_score({}, {"q1": {0}}) == 0.0


# ===================================================================
# Test ndcg_at_k
# ===================================================================


class TestNdcgAtK:
    def test_ideal_ranking(self) -> None:
        """Perfect ranking gives nDCG=1.0."""
        retrieved = [0, 1, 2]
        relevance = {0: 2.0, 1: 1.0, 2: 0.0}
        ndcg = ndcg_at_k(retrieved, relevance, k=3)
        assert abs(ndcg - 1.0) < 1e-6

    def test_partial(self) -> None:
        """Partial ranking gives nDCG < 1.0."""
        retrieved = [2, 1, 0]  # worst first
        relevance = {0: 2.0, 1: 1.0, 2: 0.0}
        ndcg = ndcg_at_k(retrieved, relevance, k=3)
        assert ndcg < 1.0

    def test_k_zero(self) -> None:
        """k=0 returns 0.0."""
        assert ndcg_at_k([0, 1], {0: 1.0}, k=0) == 0.0

    def test_empty_retrieved(self) -> None:
        """Empty retrieved list returns 0.0."""
        assert ndcg_at_k([], {0: 1.0}, k=5) == 0.0

    def test_no_relevance(self) -> None:
        """No positive relevance returns 0.0."""
        retrieved = [0, 1]
        relevance = {0: 0.0, 1: 0.0}
        assert ndcg_at_k(retrieved, relevance, k=2) == 0.0


# ===================================================================
# Test mean_ndcg_at_k
# ===================================================================


class TestMeanNdcgAtK:
    def test_single_query(self) -> None:
        """Mean nDCG for a single query equals its nDCG."""
        results = {"q1": [0, 1, 2]}
        qrels = {"q1": {0: 2.0, 1: 1.0, 2: 0.0}}
        expected = ndcg_at_k([0, 1, 2], {0: 2.0, 1: 1.0, 2: 0.0}, k=3)
        assert abs(mean_ndcg_at_k(results, qrels, k=3) - expected) < 1e-6


# ===================================================================
# Test evaluate_all
# ===================================================================


class TestEvaluateAll:
    def test_smoke_with_known_inputs(self) -> None:
        """evaluate_all runs without error on valid inputs."""
        results = {
            "q1": [(0, 0.9), (1, 0.8), (2, 0.7)],
            "q2": [(2, 0.6), (1, 0.5), (0, 0.4)],
        }
        qrels_df = pd.DataFrame(
            {
                "query_id": ["q1", "q1", "q2"],
                "doc_id": [0, 2, 2],
                "relevance": [2.0, 1.0, 2.0],
            }
        )
        metrics = evaluate_all(results, qrels_df, ks=(1, 2))
        assert isinstance(metrics, dict)
        assert "P@1" in metrics
        assert "P@2" in metrics
        assert "R@1" in metrics
        assert "R@2" in metrics
        assert "MAP" in metrics
        assert "nDCG@1" in metrics
        assert "nDCG@2" in metrics
        assert "num_queries" in metrics

    def test_empty_results(self) -> None:
        """Empty results dict returns zero metrics."""
        qrels_df = pd.DataFrame(
            {"query_id": ["q1"], "doc_id": [0], "relevance": [1.0]}
        )
        metrics = evaluate_all({}, qrels_df, ks=(5,))
        assert metrics["MAP"] == 0.0
        assert metrics["num_queries"] == 0.0

    def test_missing_qrels_columns_raises(self) -> None:
        """Missing required columns raise ValueError."""
        qrels_df = pd.DataFrame({"bad_col": [1]})
        with pytest.raises(ValueError, match="qrels_df must contain"):
            evaluate_all({"q1": [(0, 1.0)]}, qrels_df)
