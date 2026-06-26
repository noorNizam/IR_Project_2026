"""FastAPI application for the IR Evaluation Service."""

from __future__ import annotations

from fastapi import FastAPI

from .config import HOST, PORT, SERVICE_NAME
from .router import router


def create_app() -> FastAPI:
    """Create and configure the FastAPI application.

    Returns
    -------
    FastAPI
        The configured application instance.
    """
    app = FastAPI(
        title="IR Evaluation Service",
        description="Evaluation metrics computation service",
        version="0.1.0",
    )
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.services.evaluation_service.app:app",
        host=HOST,
        port=PORT,
        reload=False,
    )
