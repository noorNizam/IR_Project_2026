"""FastAPI application for the IR Indexing Service."""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI

from .config import HOST, PORT, SERVICE_NAME
from .loader import get_state
from .router import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Check for existing index on startup.

    Parameters
    ----------
    application : FastAPI
        The FastAPI application instance.
    """
    logger.info("Starting Indexing Service ...")
    try:
        state = get_state()
        state.check_existing_index()
        if state.is_built:
            logger.info("Existing index found — service ready.")
        else:
            logger.info(
                "No existing index found. POST /build-index to create one."
            )
    except Exception as exc:
        logger.warning("Startup check failed: %s", exc)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns
    -------
    FastAPI
        The configured application instance.
    """
    app = FastAPI(
        title="IR Indexing Service",
        description="Build and manage inverted index and embeddings",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.services.indexing_service.app:app",
        host=HOST,
        port=PORT,
        reload=False,
    )
