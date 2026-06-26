"""Integration tests using real data from the argsme_touche2022 dataset.

All tests in this file are marked ``@pytest.mark.slow`` to allow
selective skipping during development (``-m "not slow"``).
"""

from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
import pytest

from src.dataloader import ArgsMeDataset
from src.preprocessing import nltk_pipeline
from src.representation import BM25Representation

# Mark all tests in this module as slow
pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def dataset() -> ArgsMeDataset:
    """Return an ArgsMeDataset instance pointing to the real data."""
    data_dir = (
        Path(__file__).resolve().parent.parent / "argsme_touche2022"
    )
    return ArgsMeDataset(data_dir)


class TestIntegrationQueries:
    def test_load_queries_returns_50_rows(
        self, dataset: ArgsMeDataset
    ) -> None:
        """All 50 queries can be loaded from the real file."""
        queries = dataset.load_queries()
        assert len(queries) == 50
        assert all(
            col in queries.columns
            for col in ("query_id", "title", "description", "narrative")
        )


class TestIntegrationDocs:
    def test_first_doc_has_required_fields(
        self, dataset: ArgsMeDataset
    ) -> None:
        """The first document in iter_docs has all required fields."""
        for doc in dataset.iter_docs():
            assert isinstance(doc, dict)
            for key in ("doc_id", "conclusion", "premises_texts", "topic"):
                assert key in doc, f"Missing key: {key}"
            assert isinstance(doc["doc_id"], str)
            assert len(doc["doc_id"]) > 0
            break


class TestIntegrationQrels:
    def test_qrels_load_with_correct_columns(
        self, dataset: ArgsMeDataset
    ) -> None:
        """Qrels can be loaded and have the expected structure."""
        qrels = dataset.load_qrels(strategy="mean")
        assert isinstance(qrels, pd.DataFrame)
        for col in ("query_id", "doc_id", "relevance", "scores_raw"):
            assert col in qrels.columns, f"Missing column: {col}"
        assert len(qrels) > 0

    def test_qrels_relevance_in_range(
        self, dataset: ArgsMeDataset
    ) -> None:
        """Qrels relevance values are within [0, 2]."""
        qrels = dataset.load_qrels(strategy="mean")
        assert qrels["relevance"].min() >= 0.0
        assert qrels["relevance"].max() <= 2.0

    def test_qrels_doc_id_no_suffix(
        self, dataset: ArgsMeDataset
    ) -> None:
        """Qrels doc IDs have __PREMISE__ / __CONC__ suffixes stripped."""
        qrels = dataset.load_qrels(strategy="mean")
        has_suffix = qrels["doc_id"].str.contains("__").any()
        assert not has_suffix, "Doc IDs still contain __ suffixes"


class TestIntegrationPreprocessing:
    def test_preprocess_100_docs_with_nltk_pipeline(
        self, dataset: ArgsMeDataset
    ) -> None:
        """The nltk pipeline can process 100 documents without error."""
        pipeline = nltk_pipeline()
        count = 0
        errors = 0
        for doc in dataset.iter_docs():
            text = dataset.build_index_text(doc)
            try:
                tokens = pipeline.process(text)
                assert isinstance(tokens, list)
            except Exception:
                errors += 1
            count += 1
            if count >= 100:
                break
        assert count == 100
        assert errors == 0, f"Encountered {errors} preprocessing errors"


class TestIntegrationBM25:
    def test_bm25_fit_and_transform_on_1000_docs(
        self, dataset: ArgsMeDataset
    ) -> None:
        """BM25 can be fitted on 1000 docs and transform works."""
        # Load 1000 docs
        texts: List[str] = []
        for doc in dataset.iter_docs():
            text = dataset.build_index_text(doc)
            texts.append(text)
            if len(texts) >= 1000:
                break

        assert len(texts) == 1000

        bm25 = BM25Representation()
        bm25.fit(texts)

        # Transform a simple query
        scores = bm25.transform(["teachers tenure"])[0]
        assert scores.shape == (1000,)
        assert np.all(scores >= 0)

        # Get top-5
        tokens = bm25._tokenizer("teachers tenure")
        top5 = bm25.get_top_n(tokens, n=5)
        assert len(top5) == 5
        for idx, score in top5:
            assert isinstance(idx, int)
            assert isinstance(score, float)
