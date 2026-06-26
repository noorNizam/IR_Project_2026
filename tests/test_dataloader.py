"""Tests for the dataloader module (R3)."""

import tempfile
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.dataloader import ArgsMeDataset, QrelsParser


# ===================================================================
# Tests for QrelsParser
# ===================================================================


class TestQrelsParserParseLine:
    def test_two_doc_ids_returns_two_tuples(self) -> None:
        """A line with two comma-separated doc IDs returns 2 tuples."""
        line = (
            "1\t"
            "Sc065954f-Ae72bc9c6__PREMISE__41,Sc065954f-Ae72bc9c6__CONC__1\t"
            "2\t2\t2\t0"
        )
        result = QrelsParser.parse_line(line)
        assert len(result) == 2
        qid1, doc1, scores1 = result[0]
        qid2, doc2, scores2 = result[1]
        assert qid1 == "1"
        assert qid2 == "1"
        assert doc1 == "Sc065954f-Ae72bc9c6__PREMISE__41"
        assert doc2 == "Sc065954f-Ae72bc9c6__CONC__1"
        assert scores1 == [2, 2, 2, 0]
        assert scores2 == [2, 2, 2, 0]

    def test_single_doc_id(self) -> None:
        """A line with a single doc ID works."""
        line = "1\tSc065954f-Ae72bc9c6__PREMISE__41\t2\t2\t2\t0"
        result = QrelsParser.parse_line(line)
        assert len(result) == 1
        assert result[0][0] == "1"

    def test_empty_line_returns_empty_list(self) -> None:
        """An empty or whitespace-only line returns []."""
        assert QrelsParser.parse_line("") == []
        assert QrelsParser.parse_line("   ") == []

    def test_malformed_line_raises(self) -> None:
        """A line with fewer than 6 fields raises ValueError."""
        with pytest.raises(ValueError, match="Expected at least 6"):
            QrelsParser.parse_line("a\tb\t1")

    def test_invalid_score_raises(self) -> None:
        """Non-integer scores raise ValueError."""
        line = "1\tdoc1\t2\ta\t2\t0"
        with pytest.raises(ValueError, match="Invalid score"):
            QrelsParser.parse_line(line)


class TestQrelsParserMapToDocId:
    def test_strips_premise_suffix(self) -> None:
        """__PREMISE__41 is stripped."""
        assert (
            QrelsParser.map_to_doc_id("Sc065954f-Ae72bc9c6__PREMISE__41")
            == "Sc065954f-Ae72bc9c6"
        )

    def test_strips_conc_suffix(self) -> None:
        """__CONC__1 is stripped."""
        assert (
            QrelsParser.map_to_doc_id("Sc065954f-Ae72bc9c6__CONC__1")
            == "Sc065954f-Ae72bc9c6"
        )

    def test_bare_id_unchanged(self) -> None:
        """A doc ID without suffix is returned unchanged."""
        assert (
            QrelsParser.map_to_doc_id("Sc065954f-Ae72bc9c6")
            == "Sc065954f-Ae72bc9c6"
        )

    def test_empty_string(self) -> None:
        """Empty string returns empty string."""
        assert QrelsParser.map_to_doc_id("") == ""


class TestQrelsParserConsolidateScores:
    def test_mean_strategy(self) -> None:
        """mean of [2, 2, 2, 0] is 1.5."""
        result = QrelsParser.consolidate_scores([2, 2, 2, 0], strategy="mean")
        assert result == 1.5

    def test_max_strategy(self) -> None:
        """max of [1, 0, 0, 0] is 1."""
        result = QrelsParser.consolidate_scores([1, 0, 0, 0], strategy="max")
        assert result == 1.0

    def test_any_strategy_positive(self) -> None:
        """any returns 1.0 if any score > 0."""
        assert (
            QrelsParser.consolidate_scores([0, 0, 1, 0], strategy="any")
            == 1.0
        )

    def test_any_strategy_all_zero(self) -> None:
        """any returns 0.0 if all scores are 0."""
        assert (
            QrelsParser.consolidate_scores([0, 0, 0, 0], strategy="any")
            == 0.0
        )

    def test_empty_raises(self) -> None:
        """Empty score list raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            QrelsParser.consolidate_scores([], strategy="mean")

    def test_invalid_strategy_raises(self) -> None:
        """Unknown strategy raises ValueError."""
        with pytest.raises(ValueError, match="Unknown consolidation"):
            QrelsParser.consolidate_scores([1, 2, 3, 4], strategy="unknown")


# ===================================================================
# Tests for ArgsMeDataset (using real data)
# ===================================================================


@pytest.fixture(scope="module")
def dataset() -> ArgsMeDataset:
    """Return an ArgsMeDataset instance pointing to the real data."""
    data_dir = (
        Path(__file__).resolve().parent.parent / "argsme_touche2022"
    )
    return ArgsMeDataset(data_dir)


class TestArgsMeDatasetLoadQueries:
    def test_returns_50_rows(self, dataset: ArgsMeDataset) -> None:
        """load_queries returns exactly 50 rows."""
        queries = dataset.load_queries()
        assert len(queries) == 50

    def test_required_columns(self, dataset: ArgsMeDataset) -> None:
        """load_queries has all required columns."""
        queries = dataset.load_queries()
        for col in ("query_id", "title", "description", "narrative"):
            assert col in queries.columns, f"Missing column: {col}"


class TestArgsMeDatasetIterDocs:
    def test_first_doc_has_required_fields(
        self, dataset: ArgsMeDataset
    ) -> None:
        """The first document has all expected fields."""
        for doc in dataset.iter_docs():
            for key in (
                "doc_id",
                "conclusion",
                "premises_texts",
                "topic",
            ):
                assert key in doc, f"Missing key: {key}"
            break

    def test_yields_dicts(self, dataset: ArgsMeDataset) -> None:
        """iter_docs yields dictionaries."""
        for doc in dataset.iter_docs():
            assert isinstance(doc, dict)
            break


class TestArgsMeDatasetBuildIndexText:
    def test_concatenates_fields(self) -> None:
        """build_index_text concatenates index_fields with spaces."""
        doc = {
            "topic": "test topic",
            "conclusion": "test conclusion",
            "premises_texts": "test premise",
            "doc_id": "abc123",
        }
        ds = ArgsMeDataset(data_dir=Path(__file__).resolve().parent.parent / "argsme_touche2022")
        text = ds.build_index_text(doc)
        assert "test topic" in text
        assert "test conclusion" in text
        assert "test premise" in text

    def test_skips_empty_fields(self) -> None:
        """Empty fields are skipped in the concatenation."""
        doc = {
            "topic": "",
            "conclusion": "only conclusion",
            "premises_texts": "",
            "doc_id": "abc123",
        }
        ds = ArgsMeDataset(data_dir=Path(__file__).resolve().parent.parent / "argsme_touche2022")
        text = ds.build_index_text(doc)
        assert text == "only conclusion"


class TestArgsMeDatasetLoadQrels:
    def test_returns_dataframe_with_correct_columns(
        self, dataset: ArgsMeDataset
    ) -> None:
        """load_qrels returns DataFrame with the right columns."""
        qrels = dataset.load_qrels(strategy="mean")
        for col in ("query_id", "doc_id", "relevance", "scores_raw"):
            assert col in qrels.columns, f"Missing column: {col}"

    def test_relevance_in_range(self, dataset: ArgsMeDataset) -> None:
        """Relevance values are in [0, 2]."""
        qrels = dataset.load_qrels(strategy="mean")
        assert qrels["relevance"].min() >= 0.0
        assert qrels["relevance"].max() <= 2.0

    def test_doc_id_suffix_stripped(self, dataset: ArgsMeDataset) -> None:
        """Doc IDs have __PREMISE__ / __CONC__ suffixes stripped."""
        qrels = dataset.load_qrels(strategy="mean")
        # Check that none of the doc IDs contain '__'
        has_suffix = qrels["doc_id"].str.contains("__").any()
        assert not has_suffix, (
            "Some doc IDs still contain __PREMISE__ / __CONC__ suffixes"
        )

    def test_consolidation_strategies_differ(
        self, dataset: ArgsMeDataset
    ) -> None:
        """Different strategies produce different results."""
        qrels_mean = dataset.load_qrels(strategy="mean")
        qrels_any = dataset.load_qrels(strategy="any")
        # At least some rows should differ
        assert not qrels_mean["relevance"].equals(qrels_any["relevance"])
