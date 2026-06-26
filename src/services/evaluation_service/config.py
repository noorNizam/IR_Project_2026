"""Configuration constants for the Evaluation Service.

Overridable via environment variables:
    IR_EVALUATION_HOST, IR_EVALUATION_PORT, IR_DATASET_DIR
"""

from __future__ import annotations

import os

HOST: str = os.environ.get("IR_EVALUATION_HOST", "0.0.0.0")
PORT: int = int(os.environ.get("IR_EVALUATION_PORT", "8004"))
SERVICE_NAME: str = "evaluation"

DATASET_DIR: str = os.environ.get(
    "IR_DATASET_DIR", "argsme_touche2022"
)
