"""Pydantic models for the Indexing Service."""

from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class BuildIndexRequest(BaseModel):
    """Request model for the ``/build-index`` endpoint.

    Parameters
    ----------
    pipeline : str, optional
        Preprocessing pipeline to use (``"bm25"`` or ``"default"``).
    train_embeddings : bool, optional
        Whether to train Word2Vec embeddings after building the index.
    sample_size : int, optional
        If > 0, only index this many documents (for testing).
    """

    pipeline: str = Field("nltk", pattern="^(nltk|minimal)$")
    train_embeddings: bool = False
    sample_size: int = 0


class BuildIndexResponse(BaseModel):
    """Response returned by the ``/build-index`` endpoint."""

    status: str
    message: str
    stats: Optional[Dict[str, object]] = None


class IndexStatusResponse(BaseModel):
    """Response returned by the ``/status`` endpoint."""

    is_built: bool
    is_building: bool
    stats: Optional[Dict[str, object]] = None
    errors: List[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response returned by the ``/health`` endpoint."""

    status: str
    service: str
    loaded: bool
    doc_count: int
