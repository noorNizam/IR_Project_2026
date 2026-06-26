"""FastAPI router for the Evaluation Service."""

from __future__ import annotations

import logging
from typing import Dict, Tuple

from fastapi import APIRouter, HTTPException

from src.evaluation.metrics import evaluate_all

from .config import SERVICE_NAME
from .loader import get_state
from .models import (
    CompareRequest,
    CompareResponse,
    EvaluateRequest,
    EvaluateResponse,
    HealthResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _require_loaded():
    """Ensure the dataset is loaded; raise 503 if it fails.

    Returns
    -------
    EvaluationServiceState
        The loaded service state.

    Raises
    ------
    HTTPException
        With status 503 if loading fails.
    """
    state = get_state()
    try:
        state.ensure_loaded()
    except Exception as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Evaluation dataset unavailable: {exc}",
        )
    return state


@router.post("/evaluate", response_model=EvaluateResponse)
def evaluate(req: EvaluateRequest) -> EvaluateResponse:
    """Evaluate a single run of results against ground-truth qrels.

    Parameters
    ----------
    req : EvaluateRequest
        Results to evaluate with rank cutoffs.

    Returns
    -------
    EvaluateResponse
        Computed metrics (P@K, R@K, MAP, nDCG@K).
    """
    state = _require_loaded()
    ks: Tuple[int, ...] = tuple(req.ks)
    metrics = evaluate_all(req.results, state.qrels_df, ks=ks)
    return EvaluateResponse(metrics=metrics)


@router.post("/compare", response_model=CompareResponse)
def compare(req: CompareRequest) -> CompareResponse:
    """Compare multiple runs of results.

    Parameters
    ----------
    req : CompareRequest
        Mapping from run name to query results.

    Returns
    -------
    CompareResponse
        Metrics for each run.
    """
    state = _require_loaded()
    ks: Tuple[int, ...] = (5, 10, 20)
    all_metrics: Dict[str, Dict[str, float]] = {}
    for run_name, results in req.runs.items():
        all_metrics[run_name] = evaluate_all(results, state.qrels_df, ks=ks)
    return CompareResponse(metrics=all_metrics)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return health status.

    Returns
    -------
    HealthResponse
        Service status with loading state.
    """
    state = get_state()
    loaded = state.is_loaded
    return HealthResponse(
        status="ok" if loaded else "loading",
        service=SERVICE_NAME,
        queries_loaded=loaded,
        qrels_loaded=loaded,
        num_queries=len(state.queries_df) if loaded and state.queries_df is not None else 0,
    )
