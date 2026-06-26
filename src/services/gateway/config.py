"""Configuration constants for the Gateway Service.

Service URLs can be overridden via environment variables:
    IR_PREPROCESSING_URL, IR_RETRIEVAL_URL, IR_REFINEMENT_URL,
    IR_EVALUATION_URL, IR_INDEXING_URL
"""

from __future__ import annotations

import os
from typing import Dict

HOST: str = "0.0.0.0"
PORT: int = 8000
SERVICE_NAME: str = "gateway"

SERVICE_URLS: Dict[str, str] = {
    "preprocessing": os.environ.get(
        "IR_PREPROCESSING_URL", "http://127.0.0.1:8001"
    ),
    "retrieval": os.environ.get(
        "IR_RETRIEVAL_URL", "http://127.0.0.1:8002"
    ),
    "refinement": os.environ.get(
        "IR_REFINEMENT_URL", "http://127.0.0.1:8003"
    ),
    "evaluation": os.environ.get(
        "IR_EVALUATION_URL", "http://127.0.0.1:8004"
    ),
    "indexing": os.environ.get(
        "IR_INDEXING_URL", "http://127.0.0.1:8005"
    ),
}
