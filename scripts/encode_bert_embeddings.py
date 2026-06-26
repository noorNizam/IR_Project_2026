"""Encode the corpus with a Sentence-Transformers (BERT) model.

Produces ``data/embeddings/bert_doc_embeddings.npy`` — a second, distinct
embedding type that the parallel hybrid can fuse alongside BM25, TF-IDF and
Word2Vec (R2 Note 4: combining more than one embedding model).

This is an OPTIONAL, one-off and **compute-heavy** step (it encodes all
365K documents with a transformer). The retrieval service degrades
gracefully when the output file is absent — the ``embedding_bert`` parallel
sub-model is simply unavailable until this script is run.

Usage:
    python scripts/encode_bert_embeddings.py
    python scripts/encode_bert_embeddings.py --sample 5000
    python scripts/encode_bert_embeddings.py --model all-MiniLM-L6-v2 --batch-size 64
"""

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np

# Ensure project root is on sys.path
_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

from src.dataloader import ArgsMeDataset

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Encode the argsme corpus with a Sentence-Transformers model."
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Number of docs to encode (0 = all).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="all-MiniLM-L6-v2",
        help="Sentence-Transformers model name.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=64,
        help="Encoding batch size.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to argsme dataset directory.",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output .npy path for the doc embeddings.",
    )
    args = parser.parse_args()

    # Lazy import so the dependency is only required when actually encoding.
    from sentence_transformers import SentenceTransformer

    data_dir = (
        Path(args.data_dir) if args.data_dir else _proj_root / "argsme_touche2022"
    )
    output_path = (
        Path(args.output)
        if args.output
        else _proj_root / "data" / "embeddings" / "bert_doc_embeddings.npy"
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)

    dataset = ArgsMeDataset(data_dir)
    texts = []
    for i, doc in enumerate(dataset.iter_docs()):
        if args.sample and i >= args.sample:
            break
        texts.append(dataset.build_index_text(doc))

    logger.info(
        "Encoding %d documents with '%s' (batch_size=%d) ...",
        len(texts),
        args.model,
        args.batch_size,
    )

    model = SentenceTransformer(args.model)
    t0 = time.perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=args.batch_size,
        show_progress_bar=True,
        convert_to_numpy=True,
    )
    elapsed = time.perf_counter() - t0

    np.save(str(output_path), embeddings.astype(np.float32))
    logger.info(
        "Saved %s embeddings of shape %s in %.1fs to %s",
        args.model,
        embeddings.shape,
        elapsed,
        output_path,
    )
    print(
        "\nDone. Restart the Retrieval Service and add 'embedding_bert' to the "
        "parallel hybrid 'models' list to fuse this second embedding type."
    )


if __name__ == "__main__":
    main()
