"""Pydantic models for the Refinement Service."""

from __future__ import annotations

from typing import Dict, List, Tuple

from pydantic import BaseModel, Field


class RefineRequest(BaseModel):
    """Request model for the ``/refine`` endpoint.

    Parameters
    ----------
    query : str
        The query string to refine.
    """

    query: str = Field(..., min_length=1)


class RefineResponse(BaseModel):
    """Response returned by the ``/refine`` endpoint.

    Parameters
    ----------
    original_query : str
        The original query string.
    refined_query : str
        The refined query string.
    corrections : Dict[str, List[Tuple[str, int]]]
        Spelling corrections applied.
    synonyms_added : Dict[str, List[str]]
        Synonyms added per term.
    suggestions : List[Tuple[str, int]]
        Autocomplete suggestions.
    """

    original_query: str
    refined_query: str
    corrections: Dict[str, List[Tuple[str, int]]] = Field(default_factory=dict)
    synonyms_added: Dict[str, List[str]] = Field(default_factory=dict)
    suggestions: List[Tuple[str, int]] = Field(default_factory=list)


class RefineAndSearchRequest(BaseModel):
    """Request model for the ``/refine-and-search`` endpoint.

    Parameters
    ----------
    query : str
        The query string to refine and search.
    top_k : int, optional
        Maximum number of results (default 10).
    scorer : str, optional
        Scorer method (``"bm25"`` or ``"tfidf"``).
    scorer_kwargs : Dict[str, float], optional
        Additional keyword arguments for the scorer.
    """

    query: str = Field(..., min_length=1)
    top_k: int = Field(10, ge=1, le=1000)
    scorer: str = Field("bm25", pattern="^(bm25|tfidf)$")
    scorer_kwargs: Dict[str, float] = Field(default_factory=dict)


class RefineAndSearchResponse(BaseModel):
    """Response returned by the ``/refine-and-search`` endpoint.

    Parameters
    ----------
    original_query : str
        The original query string.
    refined_query : str
        The refined query string.
    results : List[dict]
        Search results from the Retrieval Service.
    total_hits : int
        Number of results.
    """

    original_query: str
    refined_query: str
    results: List[dict]
    total_hits: int


class SuggestRequest(BaseModel):
    """Request model for the ``/suggest`` endpoint.

    Parameters
    ----------
    prefix : str
        The prefix to autocomplete.
    top_n : int, optional
        Maximum number of suggestions (default 5).
    """

    prefix: str = Field(..., min_length=1)
    top_n: int = Field(5, ge=1, le=20)


class SuggestResponse(BaseModel):
    """Response returned by the ``/suggest`` endpoint.

    Parameters
    ----------
    suggestions : List[Tuple[str, int]]
        ``(term, doc_frequency)`` pairs.
    """

    suggestions: List[Tuple[str, int]]


class HealthResponse(BaseModel):
    """Response returned by the ``/health`` endpoint.

    Parameters
    ----------
    status : str
        Service status.
    service : str
        Service name.
    loaded : bool
        Whether the model is loaded.
    """

    status: str
    service: str
    loaded: bool
