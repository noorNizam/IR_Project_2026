"""Benchmark the representation models (R2) on a sampled corpus.

Measures fit time, query time, and memory for TF-IDF, BM25, and
Word2Vec.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

import numpy as np

# Ensure project root is on sys.path so we can import from src/
_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

from src.dataloader import ArgsMeDataset
from src.representation import (
    BM25Representation,
    EmbeddingRepresentation,
    TfidfRepresentation,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)


def run_benchmark(
    dataset: ArgsMeDataset,
    sample_size: int = 5000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Benchmark representation models on a sample.

    Parameters
    ----------
    dataset : ArgsMeDataset
        Dataset reader.
    sample_size : int, default=5000
        Number of documents to sample.
    seed : int, default=42
        Random seed.

    Returns
    -------
    Dict[str, Any]
        Nested dict of results, keyed by model name, with metrics.
    """
    rng = np.random.default_rng(seed)

    # Collect sample documents
    sample_texts: List[str] = []
    doc_count = 0
    for doc in dataset.iter_docs():
        text = dataset.build_index_text(doc)
        sample_texts.append(text)
        doc_count += 1
        if doc_count >= sample_size:
            break

    logger.info("Loaded %d documents for benchmarking", len(sample_texts))

    # Also load sample queries
    queries_df = dataset.load_queries()
    query_texts = queries_df["title"].tolist()[:10]  # Use first 10 queries
    logger.info("Using %d queries for query-time benchmarks", len(query_texts))

    results: Dict[str, Any] = {
        "sample_size": len(sample_texts),
        "num_queries": len(query_texts),
        "models": {},
    }

    # ------------------------------------------------------------------
    # TF-IDF
    # ------------------------------------------------------------------
    logger.info("Benchmarking TF-IDF ...")
    tfidf = TfidfRepresentation(max_features=50000)

    t0 = time.perf_counter()
    tfidf.fit(sample_texts)
    fit_time = time.perf_counter() - t0
    vocab_size = tfidf.vocabulary_size
    logger.info("  Fit: %.3f sec, vocab: %d", fit_time, vocab_size)

    # Transform with sparse_output=True to avoid OOM
    t0 = time.perf_counter()
    _ = tfidf.transform(sample_texts, sparse_output=True)
    transform_time = time.perf_counter() - t0
    logger.info("  Transform (sparse): %.3f sec", transform_time)

    # Query time
    t0 = time.perf_counter()
    for q in query_texts:
        _ = tfidf.transform([q])
    query_time = time.perf_counter() - t0
    logger.info("  Query time: %.3f sec for %d queries", query_time, len(query_texts))

    results["models"]["tfidf"] = {
        "fit_time_sec": round(fit_time, 3),
        "transform_time_sec": round(transform_time, 3),
        "vocab_size": vocab_size,
        "avg_query_time_sec": round(query_time / len(query_texts), 5),
    }

    # ------------------------------------------------------------------
    # BM25
    # ------------------------------------------------------------------
    logger.info("Benchmarking BM25 ...")
    bm25 = BM25Representation()

    t0 = time.perf_counter()
    bm25.fit(sample_texts)
    fit_time = time.perf_counter() - t0
    logger.info("  Fit: %.3f sec", fit_time)

    t0 = time.perf_counter()
    for q in query_texts:
        _ = bm25.transform([q])
    query_time = time.perf_counter() - t0
    logger.info("  Query time: %.3f sec for %d queries", query_time, len(query_texts))

    results["models"]["bm25"] = {
        "fit_time_sec": round(fit_time, 3),
        "avg_query_time_sec": round(query_time / len(query_texts), 5),
    }

    # ------------------------------------------------------------------
    # Word2Vec
    # ------------------------------------------------------------------
    logger.info("Benchmarking Word2Vec ...")
    w2v = EmbeddingRepresentation(
        encoder="word2vec",
        vector_size=100,
        min_count=5,
        workers=4,
    )

    t0 = time.perf_counter()
    w2v.fit(sample_texts)
    fit_time = time.perf_counter() - t0
    logger.info("  Fit: %.3f sec", fit_time)

    t0 = time.perf_counter()
    for q in query_texts:
        _ = w2v.transform([q])
    query_time = time.perf_counter() - t0
    logger.info("  Query time: %.3f sec for %d queries", query_time, len(query_texts))

    results["models"]["word2vec"] = {
        "fit_time_sec": round(fit_time, 3),
        "avg_query_time_sec": round(query_time / len(query_texts), 5),
    }

    return results


def print_table(results: Dict[str, Any]) -> None:
    """Print a human-readable comparison table."""
    print("\n" + "=" * 85)
    print(
        f"{'Model':<15} {'Fit(s)':>9} {'Transform(s)':>13} "
        f"{'Query(s)':>9} {'Vocab':>8}"
    )
    print("-" * 85)
    for model_name, metrics in results["models"].items():
        transform_str = str(metrics.get("transform_time_sec", "N/A"))
        print(
            f"{model_name:<15} {metrics['fit_time_sec']:>9.3f} "
            f"{transform_str:>13} "
            f"{metrics['avg_query_time_sec']:>9.5f} "
            f"{metrics.get('vocab_size', 'N/A'):>8}"
        )
    print("=" * 85)
    print(f"Sample size: {results['sample_size']} documents")
    print(f"Queries: {results['num_queries']}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark representation models on argsme dataset."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=5000,
        help="Number of documents to sample (default: 5000).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save JSON report.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to argsme dataset directory.",
    )
    args = parser.parse_args()

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = (
            Path(__file__).resolve().parent.parent / "argsme_touche2022"
        )

    logger.info("Using dataset directory: %s", data_dir)
    dataset = ArgsMeDataset(data_dir)

    results = run_benchmark(dataset, sample_size=args.sample_size)
    print_table(results)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(results, fh, indent=2)
        logger.info("Report saved to: %s", output_path)
    else:
        print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
