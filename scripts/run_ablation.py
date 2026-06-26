"""Ablation study: baseline vs enhanced retrieval models.

Runs BM25 (default) as the baseline, then evaluates all enhanced
variants (tuned BM25, TF-IDF, Embedding, Hybrid serial/parallel) and
prints Δ (delta) metrics showing improvement over baseline.

Usage:
    python scripts/run_ablation.py [--output results.json] [--data-dir ...]
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

from scripts._eval_ranking import rank_docs
from src.dataloader import ArgsMeDataset
from src.evaluation import evaluate_all
from src.preprocessing import nltk_pipeline
from src.representation import (
    BM25Representation,
    EmbeddingRepresentation,
    ParallelHybridRepresentation,
    SerialHybridRepresentation,
    TfidfRepresentation,
)

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Baseline + enhanced model definitions
# ---------------------------------------------------------------------------

BASELINE_NAME = "baseline (bm25_default)"

ENHANCED_MODELS: List[Tuple[str, Any]] = [
    (
        "bm25_1.2_0.5",
        lambda: BM25Representation(k1=1.2, b=0.5),
    ),
    (
        "bm25_2.0_0.8",
        lambda: BM25Representation(k1=2.0, b=0.8),
    ),
    (
        "tfidf_default",
        lambda: TfidfRepresentation(max_features=50000),
    ),
    (
        "embedding_word2vec",
        lambda: EmbeddingRepresentation(
            encoder="word2vec",
            tokenizer=nltk_pipeline().process,
        ),
    ),
    (
        "serial_hybrid_bm25_w2v",
        lambda: SerialHybridRepresentation(
            name="serial_hybrid_bm25_w2v",
            first_stage=BM25Representation(),
            second_stage=EmbeddingRepresentation(
                encoder="word2vec",
                tokenizer=nltk_pipeline().process,
            ),
            top_n=200,
        ),
    ),
    (
        "serial_hybrid_tfidf_w2v",
        lambda: SerialHybridRepresentation(
            name="serial_hybrid_tfidf_w2v",
            first_stage=TfidfRepresentation(max_features=50000),
            second_stage=EmbeddingRepresentation(
                encoder="word2vec",
                tokenizer=nltk_pipeline().process,
            ),
            top_n=200,
        ),
    ),
    (
        "parallel_hybrid_rrf",
        lambda: ParallelHybridRepresentation(
            name="parallel_hybrid_rrf",
            models=[
                TfidfRepresentation(max_features=50000),
                BM25Representation(),
                EmbeddingRepresentation(
                    encoder="word2vec",
                    tokenizer=nltk_pipeline().process,
                ),
            ],
            fusion_method="rrf",
        ),
    ),
    (
        "parallel_hybrid_combsum",
        lambda: ParallelHybridRepresentation(
            name="parallel_hybrid_combsum",
            models=[
                TfidfRepresentation(max_features=50000),
                BM25Representation(),
                EmbeddingRepresentation(
                    encoder="word2vec",
                    tokenizer=nltk_pipeline().process,
                ),
            ],
            fusion_method="combsum",
        ),
    ),
    (
        "parallel_hybrid_combmnz",
        lambda: ParallelHybridRepresentation(
            name="parallel_hybrid_combmnz",
            models=[
                TfidfRepresentation(max_features=50000),
                BM25Representation(),
                EmbeddingRepresentation(
                    encoder="word2vec",
                    tokenizer=nltk_pipeline().process,
                ),
            ],
            fusion_method="combmnz",
        ),
    ),
]

# ---------------------------------------------------------------------------
# Single-model evaluation (same logic as evaluate_hybrid_models)
# ---------------------------------------------------------------------------


def evaluate_model(
    model: Any,
    dataset: ArgsMeDataset,
    top_k: int = 100,
) -> Dict[str, Any]:
    """Fit a single model, run all queries, return metrics + timing."""
    queries_df = dataset.load_queries()
    qrels_df = dataset.load_qrels(strategy="mean")

    corpus_texts: List[str] = []
    doc_ids: List[str] = []
    for doc in dataset.iter_docs():
        text = dataset.build_index_text(doc)
        corpus_texts.append(text)
        doc_ids.append(doc["doc_id"])

    fit_start = time.perf_counter()
    model.fit(corpus_texts)
    fit_time = time.perf_counter() - fit_start

    query_start = time.perf_counter()

    # TF-IDF needs per-document vectors to rank by cosine; compute once.
    tfidf_doc_vecs = (
        model.transform(corpus_texts, sparse_output=True)
        if isinstance(model, TfidfRepresentation)
        else None
    )

    all_results: Dict[str, List[Tuple[str, float]]] = {}
    for _, q_row in queries_df.iterrows():
        qid = str(q_row["query_id"])
        query_text = q_row["title"]
        all_results[qid] = rank_docs(
            model, query_text, doc_ids, top_k, tfidf_doc_vecs
        )

    query_time = time.perf_counter() - query_start

    metrics = evaluate_all(all_results, qrels_df, ks=(5, 10, 20))

    return {
        "fit_time_sec": round(fit_time, 3),
        "query_time_sec": round(query_time, 3),
        "num_docs": len(corpus_texts),
        "num_queries": len(queries_df),
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
    }


# ---------------------------------------------------------------------------
# Ablation runner
# ---------------------------------------------------------------------------


def print_ablation_table(
    baseline_result: Dict[str, Any],
    enhanced_results: List[Dict[str, Any]],
) -> None:
    """Print comparison table with Δ (delta) columns."""
    metric_keys = ["P@5", "P@10", "P@20", "R@5", "R@10", "R@20", "MAP",
                   "nDCG@5", "nDCG@10", "nDCG@20"]

    baseline_metrics = baseline_result["metrics"]

    print("\n" + "=" * 160)
    print("ABLATION STUDY: Baseline vs Enhanced Models")
    print("=" * 160)
    print(f"Baseline: {BASELINE_NAME}")
    print(f"Corpus docs: {baseline_result['num_docs']}")
    print(f"Queries: {baseline_result['num_queries']}")
    print("=" * 160)

    # Header
    header = f"{'Model':<30}"
    for mk in metric_keys:
        header += f" {mk:>8}"
    header += f" {'Δ Avg':>8}"
    print(header)
    print("-" * 160)

    # Baseline row
    baseline_avg = np.mean([baseline_metrics.get(mk, 0) for mk in metric_keys])
    row = f"{BASELINE_NAME:<30}"
    for mk in metric_keys:
        row += f" {baseline_metrics.get(mk, 0):>8.4f}"
    row += f" {'—':>8}"
    print(row)
    print("-" * 160)

    # Enhanced rows
    for result in enhanced_results:
        model_name = result["model"]
        m = result["metrics"]
        deltas = []
        row = f"{model_name:<30}"
        for mk in metric_keys:
            val = m.get(mk, 0)
            base_val = baseline_metrics.get(mk, 0)
            delta = val - base_val
            deltas.append(delta)
            row += f" {val:>8.4f}"
        avg_delta = np.mean(deltas)
        sign = "+" if avg_delta >= 0 else ""
        row += f" {sign}{avg_delta:>7.4f}"
        print(row)

    print("=" * 160)

    # Summary: best per metric
    print("\nBEST MODEL PER METRIC:")
    print("-" * 80)
    for mk in metric_keys:
        best_val = baseline_metrics.get(mk, 0)
        best_name = BASELINE_NAME
        for result in enhanced_results:
            val = result["metrics"].get(mk, 0)
            if val > best_val:
                best_val = val
                best_name = result["model"]
        delta = best_val - baseline_metrics.get(mk, 0)
        sign = "+" if delta >= 0 else ""
        print(f"  {mk:>10}: {best_val:.4f}  ({best_name})  Δ={sign}{delta:.4f}")

    print()


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Ablation study: baseline vs enhanced models."
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=100,
        help="Number of results to retrieve per query (default: 100).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Path to save full ablation JSON report.",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Path to argsme dataset directory.",
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=None,
        help="Specific enhanced models to run (default: all).",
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

    # ---- Baseline ----
    logger.info("=" * 60)
    logger.info("Running BASELINE: %s", BASELINE_NAME)
    baseline_model = BM25Representation()
    baseline_result = evaluate_model(baseline_model, dataset, top_k=args.top_k)
    baseline_result["model"] = BASELINE_NAME
    logger.info("Baseline metrics: %s", json.dumps(baseline_result["metrics"]))

    # ---- Enhanced models ----
    enhanced_results: List[Dict[str, Any]] = []
    model_defs = ENHANCED_MODELS

    if args.models:
        model_defs = [
            (name, builder)
            for name, builder in model_defs
            if name in args.models
        ]
        missing = set(args.models) - {n for n, _ in model_defs}
        if missing:
            logger.warning("Unknown models: %s", missing)

    for model_name, builder in model_defs:
        logger.info("Running enhanced model: %s", model_name)
        try:
            model = builder()
            result = evaluate_model(model, dataset, top_k=args.top_k)
            result["model"] = model_name
            enhanced_results.append(result)
            logger.info(
                "%s metrics: %s", model_name, json.dumps(result["metrics"])
            )
        except Exception:
            logger.exception("Failed to evaluate model: %s", model_name)

    # ---- Print ablation table ----
    print_ablation_table(baseline_result, enhanced_results)

    # ---- Save ----
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "baseline": baseline_result,
            "enhanced": enhanced_results,
        }
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(report, fh, indent=2)
        logger.info("Ablation report saved to: %s", output_path)

    # Print summary deltas as JSON for programmatic consumption
    summary = {}
    for mk in ["MAP", "P@10", "R@10", "nDCG@10"]:
        best_val = baseline_result["metrics"].get(mk, 0)
        best_name = BASELINE_NAME
        for r in enhanced_results:
            val = r["metrics"].get(mk, 0)
            if val > best_val:
                best_val = val
                best_name = r["model"]
        summary[mk] = {
            "baseline": baseline_result["metrics"].get(mk, 0),
            "best": best_val,
            "best_model": best_name,
            "delta": round(best_val - baseline_result["metrics"].get(mk, 0), 4),
        }
    print("\nABLATION SUMMARY (key metrics):")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
