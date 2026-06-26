"""FastAPI application for the IR Refinement Service."""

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
    """Load the refinement components on startup.

    Parameters
    ----------
    application : FastAPI
        The FastAPI application instance.
    """
    logger.info("Starting Refinement Service — loading components ...")
    try:
        get_state().load_all()
    except Exception as exc:
        logger.error("Refinement loading failed: %s", exc)
    yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns
    -------
    FastAPI
        The configured application instance.
    """
    app = FastAPI(
        title="IR Refinement Service",
        description="Query refinement, spelling correction, synonym expansion, and autocomplete",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.services.refinement_service.app:app",
        host=HOST,
        port=PORT,
        reload=False,
    )
