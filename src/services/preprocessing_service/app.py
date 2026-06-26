"""FastAPI application for the IR Preprocessing Service."""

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
        title="IR Preprocessing Service",
        description="Tokenization and text processing service",
        version="0.1.0",
    )
    app.include_router(router)
    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "src.services.preprocessing_service.app:app",
        host=HOST,
        port=PORT,
        reload=False,
    )
