"""FastAPI router for the Refinement Service."""

from __future__ import annotations

import logging
from typing import List, Tuple

import httpx
from fastapi import APIRouter, HTTPException
from fastapi.responses import JSONResponse

from . import config
from .loader import get_state
from .models import (
    HealthResponse,
    RefineAndSearchRequest,
    RefineAndSearchResponse,
    RefineRequest,
    RefineResponse,
    SuggestRequest,
    SuggestResponse,
)

logger = logging.getLogger(__name__)

router = APIRouter()


def _require_loaded():
    """Check that the service state is loaded; raise 503 if not.

    Returns
    -------
    RefinementServiceState
        The loaded service state.

    Raises
    ------
    HTTPException
        With status 503 if not loaded.
    """
    state = get_state()
    if not state.is_loaded:
        raise HTTPException(
            status_code=503,
            detail="Refinement service not loaded yet.",
        )
    return state


@router.post("/refine", response_model=RefineResponse)
def refine(req: RefineRequest) -> RefineResponse:
    """Run the full query refinement pipeline.

    Parameters
    ----------
    req : RefineRequest
        The query to refine.

    Returns
    -------
    RefineResponse
        Original and refined query with corrections, synonyms, and
        suggestions.
    """
    state = _require_loaded()
    result = state.query_refiner.refine(req.query)
    return RefineResponse(
        original_query=result.original_query,
        refined_query=result.refined_query,
        corrections=result.corrections,
        synonyms_added=result.synonyms_added,
        suggestions=result.suggestions,
    )


@router.post("/refine-and-search", response_model=RefineAndSearchResponse)
def refine_and_search(req: RefineAndSearchRequest) -> RefineAndSearchResponse:
    """Refine the query and forward to the Retrieval Service for search.

    Parameters
    ----------
    req : RefineAndSearchRequest
        The query and search parameters.

    Returns
    -------
    RefineAndSearchResponse
        Original and refined query with search results.

    Raises
    ------
    HTTPException
        If the Retrieval Service returns an error.
    """
    state = _require_loaded()
    refinement = state.query_refiner.refine(req.query)

    try:
        with httpx.Client(timeout=120.0) as client:
            resp = client.post(
                f"{config.RETRIEVAL_URL}/search",
                json={
                    "query": refinement.refined_query,
                    "top_k": req.top_k,
                    "scorer": req.scorer,
                    "scorer_kwargs": req.scorer_kwargs,
                },
            )
            resp.raise_for_status()
            search_data = resp.json()
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Retrieval Service unavailable: {exc}",
        )
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=502,
            detail=f"Retrieval Service error: {exc}",
        )

    return RefineAndSearchResponse(
        original_query=req.query,
        refined_query=refinement.refined_query,
        results=search_data["results"],
        total_hits=search_data["total_hits"],
    )


@router.post("/suggest", response_model=SuggestResponse)
def suggest(req: SuggestRequest) -> SuggestResponse:
    """Return autocomplete suggestions for a prefix.

    Parameters
    ----------
    req : SuggestRequest
        The prefix and maximum number of suggestions.

    Returns
    -------
    SuggestResponse
        List of ``(term, doc_frequency)`` pairs.
    """
    state = _require_loaded()
    suggestions: List[Tuple[str, int]] = state.query_suggestor.suggest(req.prefix)
    suggestions = suggestions[: req.top_n]
    return SuggestResponse(suggestions=suggestions)


@router.get("/suggest", response_model=SuggestResponse)
def suggest_get(prefix: str, top_n: int = 5) -> SuggestResponse:
    """Return autocomplete suggestions via GET query parameters.

    Parameters
    ----------
    prefix : str
        The prefix to autocomplete.
    top_n : int, optional
        Maximum number of suggestions (default 5).

    Returns
    -------
    SuggestResponse
        List of ``(term, doc_frequency)`` pairs.
    """
    state = _require_loaded()
    suggestions: List[Tuple[str, int]] = state.query_suggestor.suggest(prefix)
    suggestions = suggestions[:top_n]
    return SuggestResponse(suggestions=suggestions)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return health status.

    Returns
    -------
    HealthResponse
        Service status with loading state.
    """
    state = get_state()
    return HealthResponse(
        status="ok" if state.is_loaded else "loading",
        service=config.SERVICE_NAME,
        loaded=state.is_loaded,
    )
