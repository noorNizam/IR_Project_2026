"""Pydantic models for the Evaluation Service."""

from __future__ import annotations

from typing import Dict, List, Tuple

from pydantic import BaseModel, Field


class EvaluateRequest(BaseModel):
    """Request model for the ``/evaluate`` endpoint.

    Parameters
    ----------
    results : Dict[str, List[Tuple[str, float]]]
        Mapping from query ID to ranked list of ``(doc_id, score)``
        tuples, where doc_id is an external document ID (string).
    ks : List[int], optional
        Rank cutoffs to evaluate (default ``[5, 10, 20]``).
    """

    results: Dict[str, List[Tuple[str, float]]]
    ks: List[int] = Field(default=[5, 10, 20], min_length=1)


class EvaluateResponse(BaseModel):
    """Response returned by the ``/evaluate`` endpoint.

    Parameters
    ----------
    metrics : Dict[str, float]
        Dictionary of metric names to values.
    """

    metrics: Dict[str, float]


class CompareRequest(BaseModel):
    """Request model for the ``/compare`` endpoint.

    Parameters
    ----------
    runs : Dict[str, Dict[str, List[Tuple[str, float]]]]
        Mapping from run name to a dict of query ID to ranked results.
        Each result is ``(external_doc_id, score)``.
    """

    runs: Dict[str, Dict[str, List[Tuple[str, float]]]]


class CompareResponse(BaseModel):
    """Response returned by the ``/compare`` endpoint.

    Parameters
    ----------
    metrics : Dict[str, Dict[str, float]]
        Mapping from run name to metric dictionary.
    """

    metrics: Dict[str, Dict[str, float]]


class HealthResponse(BaseModel):
    """Response returned by the ``/health`` endpoint.

    Parameters
    ----------
    status : str
        Service status.
    service : str
        Service name.
    queries_loaded : bool
        Whether queries are loaded.
    qrels_loaded : bool
        Whether qrels are loaded.
    num_queries : int
        Number of loaded queries.
    """

    status: str
    service: str
    queries_loaded: bool
    qrels_loaded: bool
    num_queries: int
