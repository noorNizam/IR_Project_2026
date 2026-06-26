"""Shared fixtures and helpers for service tests."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.indexing.inverted_index import InvertedIndex
from src.indexing.postings import DocIdMapping
from src.indexing.serialization import load_index
from src.preprocessing.factory import nltk_pipeline
from src.query.processor import QueryProcessor


# ---------------------------------------------------------------------------
# Helper: build a mini in-memory InvertedIndex for testing
# ---------------------------------------------------------------------------
def build_mini_index() -> InvertedIndex:
    """Build a small in-memory InvertedIndex with 3 test documents.

    Returns
    -------
    InvertedIndex
        A fitted index with 3 documents.
    """
    docs = [
        ("1", "the cat in the hat"),
        ("2", "the dog and the cat"),
        ("3", "mat on the floor"),
    ]
    pipeline = nltk_pipeline()
    index = InvertedIndex(pipeline=pipeline.process)
    index.fit(docs)
    return index


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(scope="module")
def app_preprocessing() -> TestClient:
    """TestClient for the Preprocessing Service."""
    from src.services.preprocessing_service.app import create_app

    app = create_app()
    return TestClient(app)


@pytest.fixture(scope="module")
def app_retrieval() -> TestClient:
    """TestClient for the Retrieval Service.

    Uses a mini in-memory InvertedIndex instead of loading the real one.
    """
    from src.services.retrieval_service.app import create_app
    from src.services.retrieval_service.loader import get_state

    state = get_state()
    state.index = build_mini_index()
    state.query_processor = QueryProcessor(state.index, nltk_pipeline())
    state.is_loaded = True
    state.load_errors = []
    state.corpus_texts = [
        "the cat in the hat",
        "the dog and the cat",
        "mat on the floor",
    ]

    app = create_app()
    return TestClient(app)


@pytest.fixture
def app_retrieval_not_loaded() -> TestClient:
    """TestClient for the Retrieval Service with NO index loaded.

    This fixture is function-scoped and saves/restores the original
    state to avoid leaking into other tests.
    """
    from src.services.retrieval_service.app import create_app
    from src.services.retrieval_service.loader import get_state

    original_loaded = get_state().is_loaded
    original_index = get_state().index
    original_qp = get_state().query_processor

    get_state().is_loaded = False
    get_state().index = None
    get_state().query_processor = None

    app = create_app()
    client = TestClient(app)

    yield client

    get_state().is_loaded = original_loaded
    get_state().index = original_index
    get_state().query_processor = original_qp


@pytest.fixture(scope="module")
def app_refinement() -> TestClient:
    """TestClient for the Refinement Service.

    Uses a mini vocabulary and mock Word2Vec model.
    """
    from gensim.models import Word2Vec
    import numpy as np
    from src.services.refinement_service.app import create_app
    from src.services.refinement_service.loader import get_state
    from src.query_refinement.corrector import SpellingCorrector
    from src.query_refinement.expander import SynonymsExpander
    from src.query_refinement.refiner import QueryRefiner
    from src.query_refinement.suggestor import QuerySuggestor
    from src.preprocessing.factory import nltk_pipeline

    vocab = [
        "cat", "dog", "floor", "hat", "mat", "the", "and",
        "running", "runs", "runner",
    ]
    term_doc_freq = {
        "cat": 2, "dog": 1, "floor": 1, "hat": 1, "mat": 1,
        "the": 3, "and": 1, "running": 1, "runs": 1, "runner": 1,
    }

    state = get_state()
    state.vocabulary = vocab
    state.term_doc_freq = term_doc_freq
    state.spelling_corrector = SpellingCorrector(vocab)
    state.query_suggestor = QuerySuggestor(vocab, term_doc_freq)

    # Train a tiny Word2Vec model
    w2v = Word2Vec(
        sentences=[["cat", "dog"], ["cat", "mat"], ["dog", "floor"]],
        vector_size=4,
        min_count=1,
        seed=42,
    )
    state.synonyms_expander = SynonymsExpander(w2v_model=w2v.wv)
    state.query_refiner = QueryRefiner(
        corrector=state.spelling_corrector,
        expander=state.synonyms_expander,
        suggestor=state.query_suggestor,
        pipeline=nltk_pipeline(),
    )
    state.is_loaded = True

    app = create_app()
    return TestClient(app)


@pytest.fixture(scope="module")
def app_evaluation() -> TestClient:
    """TestClient for the Evaluation Service.

    Loads the real qrels from the dataset.
    """
    from src.services.evaluation_service.app import create_app
    from src.services.evaluation_service.loader import get_state

    state = get_state()
    state.ensure_loaded()

    app = create_app()
    return TestClient(app)


@pytest.fixture
def app_gateway() -> TestClient:
    """TestClient for the Gateway Service with an httpx client.

    Uses an actual async client that will fail with ConnectError
    because no backends are running.
    """
    from src.services.gateway.app import create_app

    app = create_app()
    # Manually set the httpx client in app state (lifespan is not triggered by TestClient)
    app.state.httpx_client = httpx.AsyncClient(timeout=120.0)
    client = TestClient(app)
    return client
