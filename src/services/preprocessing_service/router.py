"""FastAPI router for the Preprocessing Service."""

from __future__ import annotations

from typing import Dict, List

from fastapi import APIRouter, HTTPException

from src.preprocessing.factory import (
    nltk_pipeline,
    lemmatizing_pipeline,
    minimal_pipeline,
)
from src.preprocessing.pipeline import PreprocessingPipeline

from .config import SERVICE_NAME
from .models import (
    HealthResponse,
    ProcessBatchRequest,
    ProcessBatchResponse,
    ProcessRequest,
    ProcessResponse,
    TokenizeRequest,
    TokenizeResponse,
)

router = APIRouter()

PIPELINE_FACTORIES: Dict[str, PreprocessingPipeline] = {
    "nltk": nltk_pipeline(),
    "bm25": nltk_pipeline(),
    "default": nltk_pipeline(),
    "lemmatizing": lemmatizing_pipeline(),
    "minimal": minimal_pipeline(),
}

_PIPELINE_CACHE: Dict[str, PreprocessingPipeline] = {}


def _get_pipeline(name: str) -> PreprocessingPipeline:
    """Return a cached pipeline instance by name.

    Parameters
    ----------
    name : str
        Pipeline name (``"nltk"``, ``"lemmatizing"``,
        ``"minimal"``).

    Returns
    -------
    PreprocessingPipeline

    Raises
    ------
    HTTPException
        If *name* is not a known pipeline.
    """
    if name not in _PIPELINE_CACHE:
        factory = PIPELINE_FACTORIES.get(name)
        if factory is None:
            raise HTTPException(
                status_code=400,
                detail=f"Unknown pipeline: {name!r}. "
                f"Expected one of {list(PIPELINE_FACTORIES)}",
            )
        _PIPELINE_CACHE[name] = factory
    return _PIPELINE_CACHE[name]


@router.post("/tokenize", response_model=TokenizeResponse)
def tokenize(req: TokenizeRequest) -> TokenizeResponse:
    """Tokenize input text and return tokens with metadata.

    Parameters
    ----------
    req : TokenizeRequest
        The request payload.

    Returns
    -------
    TokenizeResponse
        Tokens, pipeline name, and token count.
    """
    pipeline = _get_pipeline(req.pipeline)
    tokens = pipeline.process(req.text)
    return TokenizeResponse(
        tokens=tokens,
        pipeline=req.pipeline,
        token_count=len(tokens),
    )


@router.post("/process", response_model=ProcessResponse)
def process(req: ProcessRequest) -> ProcessResponse:
    """Tokenize input text and return tokens.

    Parameters
    ----------
    req : ProcessRequest
        The request payload.

    Returns
    -------
    ProcessResponse
        Tokens and pipeline name.
    """
    pipeline = _get_pipeline(req.pipeline)
    tokens = pipeline.process(req.text)
    return ProcessResponse(tokens=tokens, pipeline=req.pipeline)


@router.post("/process-batch", response_model=ProcessBatchResponse)
def process_batch(req: ProcessBatchRequest) -> ProcessBatchResponse:
    """Tokenize each text in a batch.

    Parameters
    ----------
    req : ProcessBatchRequest
        The request payload containing a list of texts.

    Returns
    -------
    ProcessBatchResponse
        List of token lists and pipeline name.
    """
    pipeline = _get_pipeline(req.pipeline)
    results: List[List[str]] = [pipeline.process(text) for text in req.texts]
    return ProcessBatchResponse(results=results, pipeline=req.pipeline)


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    """Return health status.

    Returns
    -------
    HealthResponse
        Always ``{"status": "ok", "service": "preprocessing"}``.
    """
    return HealthResponse(status="ok", service=SERVICE_NAME)
