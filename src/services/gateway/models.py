"""Pydantic models for the Gateway Service."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

from pydantic import BaseModel, Field


class ErrorResponse(BaseModel):
    """Error response returned by the Gateway.

    Parameters
    ----------
    detail : str
        Error description.
    service : str
        The backend service that caused the error.
    """

    detail: str
    service: str


class GatewaySearchRequest(BaseModel):
    """Request model for the Gateway ``/search`` endpoint.

    Parameters
    ----------
    query : str
        The search query.
    top_k : int, optional
        Maximum number of results (default 10).
    scorer : str, optional
        Scoring method (default ``"bm25"``).
        Supports: ``bm25``, ``tfidf``, ``embedding``, ``serial_hybrid``,
        ``parallel_hybrid``.
    scorer_kwargs : Dict[str, float], optional
        Additional scorer arguments (e.g. ``k1``, ``b`` for BM25).
    refine : bool, optional
        Whether to apply query refinement before searching
        (default ``False``).
    hybrid_config : Dict[str, object], optional
        Hybrid-specific configuration.
        For ``serial_hybrid``:
            ``{"first_stage": "bm25", "second_stage": "embedding", "top_n": 200}``
        For ``parallel_hybrid``:
            ``{"models": ["bm25", "tfidf", "embedding"], "fusion": "rrf"}``
    """

    query: str = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, le=1000)
    scorer: str = Field(
        "bm25",
        pattern="^(bm25|tfidf|embedding|serial_hybrid|parallel_hybrid)$",
    )
    scorer_kwargs: Dict[str, float] = Field(default_factory=dict)
    refine: bool = False
    hybrid_config: Dict[str, object] = Field(default_factory=dict)


class HealthResponse(BaseModel):
    """Response returned by the Gateway ``/health`` endpoint.

    Parameters
    ----------
    status : str
        Overall status.
    service : str
        Service name.
    services : Dict[str, str]
        Status of each backend service.
    """

    status: str
    service: str
    services: Dict[str, str]
