"""Build and save the inverted index on the full argsme_touche2022 dataset.

Usage:
    python scripts/build_full_index.py
    python scripts/build_full_index.py --sample 10000
"""

import argparse
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

# Ensure project root is on sys.path
_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

from src.dataloader import ArgsMeDataset
from src.indexing import (
    InvertedIndex,
    VariableByteCodec,
    save_index,
)
from src.preprocessing import nltk_pipeline, minimal_pipeline

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)


def build_index(
    data_dir: Path,
    sample_size: int = 0,
    pipeline_name: str = "bm25",
) -> Dict[str, Any]:
    """Build and save the inverted index.

    Parameters
    ----------
    data_dir : Path
        Path to the argsme dataset directory.
    sample_size : int, default=0
        If > 0, only index this many documents.
    pipeline_name : str, default="bm25"
        Pipeline to use: "bm25" or "default".

    Returns
    -------
    Dict[str, Any]
        Statistics about the build.
    """
    dataset = ArgsMeDataset(data_dir)

    pipeline = (
        nltk_pipeline() if pipeline_name == "nltk" else minimal_pipeline()
    )

    # Count total docs (or use sample_size)
    doc_iter = dataset.iter_docs()
    if sample_size > 0:
        doc_iter = _take(doc_iter, sample_size)

    # Wrap to yield (doc_id, text) tuples
    def text_iter():
        for doc in doc_iter:
            text = dataset.build_index_text(doc)
            yield doc["doc_id"], text

    logger.info(
        "Building index with pipeline='%s' on %s",
        pipeline_name,
        f"{sample_size} docs" if sample_size else "ALL docs",
    )

    t0 = time.perf_counter()
    index = InvertedIndex()
    index.fit(text_iter(), pipeline=pipeline.process)
    fit_time = time.perf_counter() - t0

    # Compute total posting entries
    total_postings = sum(len(index.get_postings(t)) for t in index.vocabulary)

    stats = {
        "doc_count": index.doc_count,
        "vocab_size": len(index.vocabulary),
        "total_postings": total_postings,
        "avgdl": round(index.avgdl, 2),
        "fit_time_sec": round(fit_time, 2),
        "pipeline": pipeline_name,
        "sample_size": sample_size,
    }

    logger.info(
        "Index built: %d docs, %d terms, %d postings, avgdl=%.2f, time=%.2fs",
        index.doc_count,
        len(index.vocabulary),
        total_postings,
        index.avgdl,
        fit_time,
    )

    return index, stats


def _take(iterator, n: int):
    """Yield at most *n* items from *iterator*."""
    for i, item in enumerate(iterator):
        if i >= n:
            break
        yield item


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build and save inverted index on argsme dataset."
    )
    parser.add_argument(
        "--sample",
        type=int,
        default=0,
        help="Number of docs to index (0 = all).",
    )
    parser.add_argument(
        "--pipeline",
        type=str,
        default="nltk",
        choices=["nltk", "minimal"],
        help="Preprocessing pipeline.",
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
        help="Output path for the index file.",
    )
    args = parser.parse_args()

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = _proj_root / "argsme_touche2022"

    output_dir = _proj_root / "data" / "index"
    output_dir.mkdir(parents=True, exist_ok=True)

    if args.output:
        output_path = Path(args.output)
    else:
        suffix = f"_sample{args.sample}" if args.sample else ""
        output_path = output_dir / f"inverted_index{suffix}.irix"

    index, stats = build_index(
        data_dir=data_dir,
        sample_size=args.sample,
        pipeline_name=args.pipeline,
    )

    t0 = time.perf_counter()
    save_index(
        index,
        output_path,
        codec=VariableByteCodec(),
        pipeline_name=f"{args.pipeline}_pipeline",
    )
    save_time = time.perf_counter() - t0

    file_size_mb = output_path.stat().st_size / (1024 * 1024)
    docmap_size_mb = (
        Path(str(output_path) + ".docmap").stat().st_size / (1024 * 1024)
    )

    stats["save_time_sec"] = round(save_time, 2)
    stats["file_size_mb"] = round(file_size_mb, 2)
    stats["docmap_size_mb"] = round(docmap_size_mb, 2)

    print("\n" + "=" * 65)
    print(f"{'Metric':<30} {'Value':>20}")
    print("-" * 65)
    for key, val in stats.items():
        print(f"{key:<30} {str(val):>20}")
    print("=" * 65)
    print(f"\nIndex saved to: {output_path}")


if __name__ == "__main__":
    main()
