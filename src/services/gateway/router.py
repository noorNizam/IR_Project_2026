"""FastAPI router for the Gateway Service.

Proxies requests to backend services and aggregates responses.
"""

from __future__ import annotations

import logging
from typing import Dict

from pathlib import Path

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates

from .config import SERVICE_NAME, SERVICE_URLS
from .models import GatewaySearchRequest, HealthResponse

TEMPLATES_DIR = Path(__file__).resolve().parent / "templates"
templates = Jinja2Templates(directory=str(TEMPLATES_DIR))

logger = logging.getLogger(__name__)

router = APIRouter()


def _get_client(request: Request) -> httpx.AsyncClient:
    """Return the httpx client stored in the application state.

    Parameters
    ----------
    request : Request
        The FastAPI request object.

    Returns
    -------
    httpx.AsyncClient
    """
    return request.app.state.httpx_client


async def _proxy(
    client: httpx.AsyncClient,
    url: str,
    method: str,
    json_body: dict = None,
    params: dict = None,
) -> JSONResponse:
    """Proxy a request to a backend service.

    Parameters
    ----------
    client : httpx.AsyncClient
        The async HTTP client.
    url : str
        Full URL of the backend endpoint.
    method : str
        HTTP method (``"GET"`` or ``"POST"``).
    json_body : dict, optional
        JSON body for POST requests.
    params : dict, optional
        Query parameters for GET requests.

    Returns
    -------
    JSONResponse
        The backend response.

    Raises
    ------
    HTTPException
        If the backend is unreachable or returns an error.
    """
    try:
        if method.upper() == "GET":
            resp = await client.get(url, params=params, timeout=120.0)
        else:
            resp = await client.post(url, json=json_body, timeout=120.0)
        resp.raise_for_status()
        return JSONResponse(content=resp.json(), status_code=resp.status_code)
    except httpx.ConnectError as exc:
        raise HTTPException(
            status_code=503,
            detail=f"Backend service at {url} unavailable: {exc}",
        )
    except httpx.HTTPStatusError as exc:
        raise HTTPException(
            status_code=exc.response.status_code,
            detail=f"Backend error from {url}: {exc.response.text}",
        )


HYBRID_SCORERS = frozenset({"embedding", "serial_hybrid", "parallel_hybrid"})


@router.get("/", response_class=HTMLResponse, include_in_schema=False)
async def index(request: Request) -> HTMLResponse:
    """Serve the Web UI.

    Parameters
    ----------
    request : Request
        The FastAPI request object.

    Returns
    -------
    HTMLResponse
        The rendered search interface.
    """
    return templates.TemplateResponse(request, "index.html", {"request": request})


@router.post("/search")
async def search(request: Request, req: GatewaySearchRequest) -> JSONResponse:
    """Proxy a search request.

    Behaviour depends on ``scorer`` and ``refine``:

    * ``refine=True`` → proxies to Refinement Service
      ``/refine-and-search``.
    * ``scorer`` in ``{embedding, serial_hybrid, parallel_hybrid}``
      → proxies to Retrieval Service ``/hybrid-search``.
    * Otherwise → proxies to Retrieval Service ``/search``.

    Parameters
    ----------
    request : Request
        The FastAPI request object.
    req : GatewaySearchRequest
        The search parameters.

    Returns
    -------
    JSONResponse
        Search results from the appropriate backend.
    """
    client = _get_client(request)
    if req.refine:
        url = f"{SERVICE_URLS['refinement']}/refine-and-search"
        return await _proxy(client, url, "POST", json_body=req.model_dump())
    if req.scorer in HYBRID_SCORERS:
        url = f"{SERVICE_URLS['retrieval']}/hybrid-search"
        return await _proxy(client, url, "POST", json_body=req.model_dump())
    url = f"{SERVICE_URLS['retrieval']}/search"
    return await _proxy(client, url, "POST", json_body=req.model_dump())


@router.post("/cluster")
async def cluster_proxy(request: Request) -> JSONResponse:
    """Proxy a clustering request to the Retrieval Service.

    Parameters
    ----------
    request : Request
        The FastAPI request object.

    Returns
    -------
    JSONResponse
        Cluster results from the Retrieval Service.
    """
    client = _get_client(request)
    body = await request.json()
    url = f"{SERVICE_URLS['retrieval']}/cluster"
    return await _proxy(client, url, "POST", json_body=body)


@router.get("/cluster/{cluster_id}")
async def cluster_detail_proxy(request: Request, cluster_id: int) -> JSONResponse:
    """Proxy a cluster detail request to the Retrieval Service.

    Parameters
    ----------
    request : Request
    cluster_id : int

    Returns
    -------
    JSONResponse
    """
    client = _get_client(request)
    url = f"{SERVICE_URLS['retrieval']}/cluster/{cluster_id}"
    params = dict(request.query_params)
    return await _proxy(client, url, "GET", params=params)


@router.get("/cluster-summary")
async def cluster_summary_proxy(request: Request) -> JSONResponse:
    """Proxy a cluster summary request to the Retrieval Service.

    Parameters
    ----------
    request : Request

    Returns
    -------
    JSONResponse
    """
    client = _get_client(request)
    url = f"{SERVICE_URLS['retrieval']}/cluster-summary"
    return await _proxy(client, url, "GET")


@router.post("/topics")
async def topics_proxy(request: Request) -> JSONResponse:
    """Proxy a topic modeling request to the Retrieval Service.

    Parameters
    ----------
    request : Request

    Returns
    -------
    JSONResponse
    """
    client = _get_client(request)
    body = await request.json()
    url = f"{SERVICE_URLS['retrieval']}/topics"
    return await _proxy(client, url, "POST", json_body=body)


@router.post("/boolean-search")
async def boolean_search(request: Request) -> JSONResponse:
    """Proxy a boolean search request.

    Parameters
    ----------
    request : Request
        The FastAPI request object.

    Returns
    -------
    JSONResponse
        Boolean search results from the Retrieval Service.
    """
    client = _get_client(request)
    body = await request.json()
    url = f"{SERVICE_URLS['retrieval']}/boolean-search"
    return await _proxy(client, url, "POST", json_body=body)


@router.get("/suggest")
async def suggest_get(request: Request) -> JSONResponse:
    """Proxy a GET autocomplete suggestion request.

    Parameters
    ----------
    request : Request
        The FastAPI request object.

    Returns
    -------
    JSONResponse
        Suggestions from the Refinement Service.
    """
    client = _get_client(request)
    url = f"{SERVICE_URLS['refinement']}/suggest"
    params = dict(request.query_params)
    return await _proxy(client, url, "GET", params=params)


@router.post("/evaluate")
async def evaluate(request: Request) -> JSONResponse:
    """Proxy an evaluation request to the Evaluation Service.

    Parameters
    ----------
    request : Request
        The FastAPI request object.

    Returns
    -------
    JSONResponse
        Evaluation metrics from the Evaluation Service.
    """
    client = _get_client(request)
    body = await request.json()
    url = f"{SERVICE_URLS['evaluation']}/evaluate"
    return await _proxy(client, url, "POST", json_body=body)


@router.post("/compare")
async def compare(request: Request) -> JSONResponse:
    """Proxy a compare request to the Evaluation Service.

    Parameters
    ----------
    request : Request
        The FastAPI request object.

    Returns
    -------
    JSONResponse
        Compared metrics from the Evaluation Service.
    """
    client = _get_client(request)
    body = await request.json()
    url = f"{SERVICE_URLS['evaluation']}/compare"
    return await _proxy(client, url, "POST", json_body=body)


@router.get("/health", response_model=HealthResponse)
async def health(request: Request) -> HealthResponse:
    """Aggregate health status from all backend services.

    Parameters
    ----------
    request : Request
        The FastAPI request object.

    Returns
    -------
    HealthResponse
        Overall status with per-service details.
    """
    client = _get_client(request)
    services_status: Dict[str, str] = {}

    for name, url in SERVICE_URLS.items():
        try:
            resp = await client.get(f"{url}/health", timeout=5.0)
            if resp.status_code == 200:
                services_status[name] = "ok"
            else:
                services_status[name] = "error"
        except httpx.ConnectError:
            services_status[name] = "unavailable"

    overall = "ok" if all(s == "ok" for s in services_status.values()) else "degraded"
    return HealthResponse(
        status=overall,
        service=SERVICE_NAME,
        services=services_status,
    )
