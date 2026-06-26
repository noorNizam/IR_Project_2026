"""FastAPI application for the IR Gateway Service.

Acts as a single entry point that proxies requests to backend
services.
"""

from __future__ import annotations

import logging
from contextlib import asynccontextmanager

import httpx
from fastapi import FastAPI

from .config import HOST, PORT, SERVICE_NAME
from .router import router

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(application: FastAPI):
    """Create and close the shared httpx client.

    Parameters
    ----------
    application : FastAPI
        The FastAPI application instance.
    """
    async with httpx.AsyncClient(timeout=120.0) as client:
        application.state.httpx_client = client
        logger.info("Gateway Service started")
        yield


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns
    -------
    FastAPI
        The configured application instance.
    """
    app = FastAPI(
        title="IR Gateway Service",
        description="Single entry point for the IR microservice architecture",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.services.gateway.app:app",
        host=HOST,
        port=PORT,
        reload=False,
    )
