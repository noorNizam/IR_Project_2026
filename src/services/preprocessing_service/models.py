"""Pydantic models for the Preprocessing Service."""

from __future__ import annotations

from typing import List

from pydantic import BaseModel, Field


class TokenizeRequest(BaseModel):
    """Request model for the ``/tokenize`` endpoint.

    Parameters
    ----------
    text : str
        The raw text to tokenize.
    pipeline : str, optional
        Pipeline name. One of ``"bm25"``, ``"default"``,
        ``"lemmatizing"``, ``"minimal"`` (default ``"bm25"``).
    """

    text: str = Field(..., min_length=1)
    pipeline: str = Field("bm25", pattern="^(bm25|default|lemmatizing|minimal)$")


class TokenizeResponse(BaseModel):
    """Response returned by the ``/tokenize`` endpoint.

    Parameters
    ----------
    tokens : List[str]
        The resulting token list.
    pipeline : str
        The pipeline used.
    token_count : int
        Number of tokens produced.
    """

    tokens: List[str]
    pipeline: str
    token_count: int


class ProcessRequest(BaseModel):
    """Request model for the ``/process`` endpoint.

    Parameters
    ----------
    text : str
        The raw text to process.
    pipeline : str, optional
        Pipeline name (default ``"bm25"``).
    """

    text: str = Field(..., min_length=1)
    pipeline: str = "bm25"


class ProcessResponse(BaseModel):
    """Response returned by the ``/process`` endpoint.

    Parameters
    ----------
    tokens : List[str]
        The resulting token list.
    pipeline : str
        The pipeline used.
    """

    tokens: List[str]
    pipeline: str


class ProcessBatchRequest(BaseModel):
    """Request model for the ``/process-batch`` endpoint.

    Parameters
    ----------
    texts : List[str]
        The texts to process.
    pipeline : str, optional
        Pipeline name (default ``"bm25"``).
    """

    texts: List[str] = Field(..., min_length=1)
    pipeline: str = "bm25"


class ProcessBatchResponse(BaseModel):
    """Response returned by the ``/process-batch`` endpoint.

    Parameters
    ----------
    results : List[List[str]]
        Token lists, one per input text.
    pipeline : str
        The pipeline used.
    """

    results: List[List[str]]
    pipeline: str


class HealthResponse(BaseModel):
    """Response returned by the ``/health`` endpoint.

    Parameters
    ----------
    status : str
        Service status (``"ok"`` or ``"error"``).
    service : str
        Service name.
    """

    status: str
    service: str
