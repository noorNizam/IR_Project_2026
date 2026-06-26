"""Configuration constants for the Indexing Service.

Overridable via environment variables:
    IR_INDEXING_HOST, IR_INDEXING_PORT, IR_DATASET_DIR,
    IR_INDEX_PATH, IR_EMBEDDINGS_DIR
"""

from __future__ import annotations

import os

HOST: str = os.environ.get("IR_INDEXING_HOST", "0.0.0.0")
PORT: int = int(os.environ.get("IR_INDEXING_PORT", "8005"))
SERVICE_NAME: str = "indexing"

DATASET_DIR: str = os.environ.get("IR_DATASET_DIR", "argsme_touche2022")
INDEX_OUTPUT_PATH: str = os.environ.get(
    "IR_INDEX_PATH", "data/index/inverted_index.irix"
)
EMBEDDINGS_DIR: str = os.environ.get(
    "IR_EMBEDDINGS_DIR", "data/embeddings"
)
WORD2VEC_MODEL_PATH: str = os.environ.get(
    "IR_W2V_PATH", "data/embeddings/word2vec.model"
)
DOC_EMBEDDINGS_PATH: str = os.environ.get(
    "IR_DOC_EMBEDDINGS_PATH", "data/embeddings/doc_embeddings.npy"
)
VOCABULARY_PATH: str = os.environ.get(
    "IR_VOCAB_PATH", "data/embeddings/vocabulary.txt"
)

USE_INDEXING_SERVICE: bool = False
