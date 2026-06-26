"""One-time script to train Word2Vec embeddings and compute doc embeddings.

Usage:
    python scripts/train_embeddings.py

Output:
    - data/embeddings/word2vec.model  — Gensim Word2Vec model
    - data/embeddings/doc_embeddings.npy  — numpy array of doc embeddings
    - data/embeddings/vocabulary.txt  — one term per line
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# Ensure project root is on sys.path for standalone execution
_proj_root = str(Path(__file__).resolve().parent.parent)
if _proj_root not in sys.path:
    sys.path.insert(0, _proj_root)

import numpy as np
from gensim.models import Word2Vec

from src.dataloader.argsme_reader import ArgsMeDataset
from src.preprocessing.factory import nltk_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger("train_embeddings")

DATASET_DIR = "argsme_touche2022"
OUTPUT_DIR = Path("data/embeddings")


def main() -> None:
    """Build Word2Vec model and document embeddings."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    logger.info("Loading dataset from %s ...", DATASET_DIR)
    dataset = ArgsMeDataset(DATASET_DIR)
    pipeline = nltk_pipeline()

    logger.info("Tokenizing all documents ...")
    tokenized_docs: list[list[str]] = []
    doc_ids: list[str] = []

    for doc in dataset.iter_docs():
        doc_id = doc.get("doc_id", "")
        text = dataset.build_index_text(doc)
        tokens = pipeline.process(text)
        if tokens:
            tokenized_docs.append(tokens)
            doc_ids.append(doc_id)

    logger.info("Tokenized %d documents.", len(tokenized_docs))

    logger.info("Training Word2Vec model (vector_size=100, min_count=2) ...")
    w2v_model = Word2Vec(
        sentences=tokenized_docs,
        vector_size=100,
        window=5,
        min_count=2,
        workers=4,
        seed=42,
        sg=1,
    )
    model_path = str(OUTPUT_DIR / "word2vec.model")
    w2v_model.save(model_path)
    logger.info("Word2Vec model saved to %s", model_path)

    logger.info("Computing document embeddings ...")
    doc_embeddings: list[np.ndarray] = []
    for tokens in tokenized_docs:
        vectors: list[np.ndarray] = []
        for token in tokens:
            if token in w2v_model.wv:
                vectors.append(w2v_model.wv[token])
        if vectors:
            emb = np.mean(vectors, axis=0)
        else:
            emb = np.zeros(w2v_model.vector_size)
        doc_embeddings.append(emb)

    embeddings_array = np.array(doc_embeddings, dtype=np.float32)
    emb_path = str(OUTPUT_DIR / "doc_embeddings.npy")
    np.save(emb_path, embeddings_array)
    logger.info(
        "Document embeddings saved to %s (shape %s)",
        emb_path,
        embeddings_array.shape,
    )

    vocab = sorted(w2v_model.wv.index_to_key)
    vocab_path = OUTPUT_DIR / "vocabulary.txt"
    with open(vocab_path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(vocab))
    logger.info(
        "Vocabulary saved to %s (%d terms)", vocab_path, len(vocab)
    )

    logger.info("All done.")


if __name__ == "__main__":
    main()
