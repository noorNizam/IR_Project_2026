"""Configuration constants for the Preprocessing Service.

Overridable via environment variables:
    IR_PREPROCESSING_HOST, IR_PREPROCESSING_PORT
"""

import os

HOST: str = os.environ.get("IR_PREPROCESSING_HOST", "0.0.0.0")
PORT: int = int(os.environ.get("IR_PREPROCESSING_PORT", "8001"))
SERVICE_NAME: str = "preprocessing"
