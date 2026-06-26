"""Configuration constants for the Refinement Service.

Overridable via environment variables:
    IR_REFINEMENT_HOST, IR_REFINEMENT_PORT, IR_INDEX_PATH,
    IR_W2V_PATH, IR_RETRIEVAL_URL
"""

from __future__ import annotations

import os

HOST: str = os.environ.get("IR_REFINEMENT_HOST", "0.0.0.0")
PORT: int = int(os.environ.get("IR_REFINEMENT_PORT", "8003"))
SERVICE_NAME: str = "refinement"

INDEX_PATH: str = os.environ.get(
    "IR_INDEX_PATH", "data/index/inverted_index.irix"
)
W2V_MODEL_PATH: str = os.environ.get(
    "IR_W2V_PATH", "data/embeddings/word2vec.model"
)
RETRIEVAL_URL: str = os.environ.get(
    "IR_RETRIEVAL_URL", "http://127.0.0.1:8002"
)
