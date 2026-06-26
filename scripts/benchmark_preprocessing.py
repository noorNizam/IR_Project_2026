"""Benchmark the preprocessing pipelines (R1) on a sampled corpus.

Measures throughput, vocabulary size, and error rates for all four
pipeline configurations.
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
from src.preprocessing import (
    PreprocessingPipeline,
    nltk_pipeline,
    lemmatizing_pipeline,
    minimal_pipeline,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Pipeline definitions
# ---------------------------------------------------------------------------

PIPELINES: Dict[str, PreprocessingPipeline] = {
    "nltk": nltk_pipeline(),
    "lemmatizing": lemmatizing_pipeline(),
    "minimal": minimal_pipeline(),
}


def run_benchmark(
    dataset: ArgsMeDataset,
    sample_size: int = 10000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Run all pipelines on a sample of documents and collect metrics.

    Parameters
    ----------
    dataset : ArgsMeDataset
        Dataset reader.
    sample_size : int, default=10000
        Number of documents to sample.
    seed : int, default=42
        Random seed for sampling.

    Returns
    -------
    Dict[str, Any]
        Nested dict of results, keyed by pipeline name, with metrics:
        ``throughput``, ``avg_tokens_per_doc``, ``vocab_size``,
        ``empty_docs``, ``max_tokens``, ``errors``, ``sample_size``.
    """
    # Collect a sample of documents
    rng = np.random.default_rng(seed)
    sample_texts: List[str] = []
    doc_count = 0
    for doc in dataset.iter_docs():
        text = dataset.build_index_text(doc)
        sample_texts.append(text)
        doc_count += 1
        if doc_count >= sample_size:
            break

    if len(sample_texts) < sample_size:
        logger.warning(
            "Only %d docs available (requested %d)",
            len(sample_texts),
            sample_size,
        )

    logger.info(
        "Loaded %d documents for benchmarking", len(sample_texts)
    )

    results: Dict[str, Any] = {
        "sample_size": len(sample_texts),
        "pipelines": {},
    }

    for pipe_name, pipeline in PIPELINES.items():
        logger.info("Benchmarking pipeline: %s", pipe_name)

        start_time = time.perf_counter()
        all_tokens: List[List[str]] = []
        errors = 0
        empty_docs = 0
        max_tokens = 0
        vocab: set = set()

        for text in sample_texts:
            try:
                tokens = pipeline.process(text)
                all_tokens.append(tokens)
                vocab.update(tokens)
                if len(tokens) == 0:
                    empty_docs += 1
                if len(tokens) > max_tokens:
                    max_tokens = len(tokens)
            except Exception as exc:
                errors += 1
                logger.warning("Pipeline error on doc: %s", exc)
                all_tokens.append([])

        elapsed = time.perf_counter() - start_time

        avg_tokens = (
            float(np.mean([len(t) for t in all_tokens]))
            if all_tokens
            else 0.0
        )

        results["pipelines"][pipe_name] = {
            "throughput": (
                round(len(sample_texts) / elapsed, 1)
                if elapsed > 0
                else 0.0
            ),
            "avg_tokens_per_doc": round(avg_tokens, 2),
            "vocab_size": len(vocab),
            "empty_docs": empty_docs,
            "max_tokens": max_tokens,
            "errors": errors,
            "elapsed_seconds": round(elapsed, 3),
        }

        logger.info(
            "  Throughput: %.1f docs/sec, avg tokens: %.1f, "
            "vocab: %d, empty: %d, errors: %d",
            results["pipelines"][pipe_name]["throughput"],
            avg_tokens,
            len(vocab),
            empty_docs,
            errors,
        )

    return results


def print_table(results: Dict[str, Any]) -> None:
    """Print a human-readable comparison table."""
    print("\n" + "=" * 95)
    print(
        f"{'Pipeline':<18} {'Docs/s':>9} {'Tok/doc':>9} "
        f"{'Vocab':>8} {'Empty':>7} {'MaxTok':>8} {'Errors':>7} {'Time(s)':>9}"
    )
    print("-" * 95)
    for pipe_name, metrics in results["pipelines"].items():
        print(
            f"{pipe_name:<18} {metrics['throughput']:>9.1f} "
            f"{metrics['avg_tokens_per_doc']:>9.2f} "
            f"{metrics['vocab_size']:>8} {metrics['empty_docs']:>7} "
            f"{metrics['max_tokens']:>8} {metrics['errors']:>7} "
            f"{metrics['elapsed_seconds']:>9.3f}"
        )
    print("=" * 95)
    print(f"Sample size: {results['sample_size']} documents\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Benchmark preprocessing pipelines on argsme dataset."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=10000,
        help="Number of documents to sample (default: 10000).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save JSON report. If not set, prints to stdout.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to argsme dataset directory. "
        "Defaults to ../argsme_touche2022 relative to script.",
    )
    args = parser.parse_args()

    # Determine dataset directory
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
