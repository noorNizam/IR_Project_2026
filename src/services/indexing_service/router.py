"""FastAPI router for the Indexing Service."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException

from .config import SERVICE_NAME
from .loader import get_state
from .models import (
    BuildIndexRequest,
    BuildIndexResponse,
    HealthResponse,
    IndexStatusResponse,
)

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return health status.

    Returns
    -------
    HealthResponse
        Service status with build state.
    """
    state = get_state()
    doc_count = 0
    if state.stats and "doc_count" in state.stats:
        doc_count = state.stats["doc_count"]
    return HealthResponse(
        status="ok" if state.is_built else "not_built",
        service=SERVICE_NAME,
        loaded=state.is_built,
        doc_count=doc_count,
    )


@router.get("/status", response_model=IndexStatusResponse)
def status() -> IndexStatusResponse:
    """Return current index build status.

    Returns
    -------
    IndexStatusResponse
        Build status with optional stats.
    """
    state = get_state()
    return IndexStatusResponse(
        is_built=state.is_built,
        is_building=state.is_building,
        stats=state.stats,
        errors=list(state.errors),
    )


@router.post("/build-index", response_model=BuildIndexResponse)
def build_index(req: BuildIndexRequest) -> BuildIndexResponse:
    """Build (or rebuild) the inverted index from the dataset.

    Parameters
    ----------
    req : BuildIndexRequest
        Build parameters (pipeline, embeddings, sample size).

    Returns
    -------
    BuildIndexResponse
        Build result with status and stats.
    """
    state = get_state()

    if state.is_building:
        raise HTTPException(
            status_code=409,
            detail="Index build is already in progress.",
        )

    try:
        stats = state.build_index(
            pipeline_name=req.pipeline,
            train_embeddings=req.train_embeddings,
            sample_size=req.sample_size,
        )
        return BuildIndexResponse(
            status="ok",
            message="Index built successfully.",
            stats=stats,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Index build failed: {exc}",
        )
