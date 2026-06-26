"""Configuration constants for the Retrieval Service.

Overridable via environment variables:
    IR_RETRIEVAL_HOST, IR_RETRIEVAL_PORT, IR_INDEX_PATH,
    IR_DOC_EMBEDDINGS_PATH
"""

from __future__ import annotations

import os

HOST: str = os.environ.get("IR_RETRIEVAL_HOST", "0.0.0.0")
PORT: int = int(os.environ.get("IR_RETRIEVAL_PORT", "8002"))
SERVICE_NAME: str = "retrieval"

INDEX_PATH: str = os.environ.get(
    "IR_INDEX_PATH", "data/index/inverted_index.irix"
)
DOC_EMBEDDINGS_PATH: str = os.environ.get(
    "IR_DOC_EMBEDDINGS_PATH", "data/embeddings/doc_embeddings.npy"
)

# Optional second embedding model (Sentence-Transformers / BERT) for the
# parallel hybrid (R2 Note 4 — combining more than one embedding type).
# Disabled gracefully when the embeddings file is absent.
BERT_DOC_EMBEDDINGS_PATH: str = os.environ.get(
    "IR_BERT_DOC_EMBEDDINGS_PATH", "data/embeddings/bert_doc_embeddings.npy"
)
BERT_MODEL_NAME: str = os.environ.get(
    "IR_BERT_MODEL_NAME", "all-MiniLM-L6-v2"
)
