"""Per-query evaluation breakdown for retrieval models.

Shows P@10, R@10, and nDCG@10 for each individual query across all
models, making it easy to spot where each model excels or fails.

Usage:
    python scripts/evaluate_per_query.py
    python scripts/evaluate_per_query.py --top-k 20
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import pandas as pd

_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

from scripts._eval_ranking import rank_docs
from src.dataloader import ArgsMeDataset
from src.evaluation import (
    average_precision,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
)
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

MODEL_DEFS: List[Tuple[str, Any]] = [
    ("bm25_default", lambda: BM25Representation()),
    ("bm25_1.2_0.5", lambda: BM25Representation(k1=1.2, b=0.5)),
    ("tfidf_default", lambda: TfidfRepresentation(max_features=50000)),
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
            name="serial_hybrid",
            first_stage=BM25Representation(),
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
]


def evaluate_single(
    model: Any,
    dataset: ArgsMeDataset,
    doc_ids: List[str],
    corpus_texts: List[str],
    queries_df: pd.DataFrame,
    qrels_df: pd.DataFrame,
    top_k: int = 10,
) -> Dict[str, Dict[str, float]]:
    """Evaluate a model, returning per-query metrics.

    Returns
    -------
    Dict[str, Dict[str, float]]
        Mapping of query_id -> {P@K, R@K, AP, nDCG@K}.
    """
    model.fit(corpus_texts)

    # TF-IDF needs per-document vectors to rank by cosine; compute once.
    tfidf_doc_vecs = (
        model.transform(corpus_texts, sparse_output=True)
        if isinstance(model, TfidfRepresentation)
        else None
    )

    qrels_relevant: Dict[str, Set[str]] = {}
    qrels_scores: Dict[str, Dict[str, float]] = {}
    for qid, group in qrels_df.groupby("query_id"):
        qid_s = str(qid)
        qrels_relevant[qid_s] = set()
        qrels_scores[qid_s] = {}
        for _, row in group.iterrows():
            doc_id = str(row["doc_id"])
            rel = float(row["relevance"])
            qrels_relevant[qid_s].add(doc_id)
            qrels_scores[qid_s][doc_id] = rel

    per_query: Dict[str, Dict[str, float]] = {}

    for _, q_row in queries_df.iterrows():
        qid = str(q_row["query_id"])
        query_text = q_row["title"]

        results_list = rank_docs(
            model, query_text, doc_ids, top_k, tfidf_doc_vecs
        )

        retrieved_ids = [str(did) for did, _ in results_list]
        relevant = qrels_relevant.get(qid, set())
        rel_scores = qrels_scores.get(qid, {})

        total_rel = len(relevant)
        p = precision_at_k(retrieved_ids, relevant, top_k)
        r = recall_at_k(retrieved_ids, relevant, top_k, total_rel) if total_rel > 0 else 0.0
        ap = average_precision(retrieved_ids, relevant, total_rel) if total_rel > 0 else 0.0
        ndcg = ndcg_at_k(retrieved_ids, rel_scores, top_k)

        per_query[qid] = {
            f"P@{top_k}": round(p, 4),
            f"R@{top_k}": round(r, 4),
            "AP": round(ap, 4),
            f"nDCG@{top_k}": round(ndcg, 4),
            "num_relevant": total_rel,
            "num_retrieved": len(retrieved_ids),
        }

    return per_query


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Per-query evaluation breakdown."
    )
    parser.add_argument(
        "--top-k", type=int, default=10,
        help="Rank cutoff (default: 10).",
    )
    parser.add_argument(
        "--data-dir", type=str, default=None,
        help="Path to argsme dataset directory.",
    )
    parser.add_argument(
        "--output", type=str, default=None,
        help="Path to save per-query JSON.",
    )
    parser.add_argument(
        "--models", type=str, nargs="+", default=None,
        help="Models to evaluate (default: all).",
    )
    args = parser.parse_args()

    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = (
            Path(__file__).resolve().parent.parent / "argsme_touche2022"
        )

    logger.info("Loading dataset from %s ...", data_dir)
    dataset = ArgsMeDataset(data_dir)
    queries_df = dataset.load_queries()
    qrels_df = dataset.load_qrels(strategy="mean")

    # Build corpus once, reuse for all models
    logger.info("Loading corpus ...")
    corpus_texts: List[str] = []
    doc_ids: List[str] = []
    for doc in dataset.iter_docs():
        corpus_texts.append(dataset.build_index_text(doc))
        doc_ids.append(doc["doc_id"])

    # Filter model defs
    model_defs = MODEL_DEFS
    if args.models:
        model_defs = [
            (n, b) for n, b in model_defs if n in args.models
        ]

    all_results: Dict[str, Dict[str, Dict[str, float]]] = {}

    for model_name, builder in model_defs:
        logger.info("Evaluating: %s", model_name)
        try:
            model = builder()
            per_query = evaluate_single(
                model, dataset, doc_ids, corpus_texts,
                queries_df, qrels_df, top_k=args.top_k,
            )
            all_results[model_name] = per_query
        except Exception:
            logger.exception("Failed to evaluate: %s", model_name)

    # ---- Print per-query table ----
    metric_keys = [f"P@{args.top_k}", f"R@{args.top_k}", "AP", f"nDCG@{args.top_k}"]

    print(f"\nPER-QUERY EVALUATION (top-{args.top_k})")
    print("=" * 40 * (len(model_defs) + 1))

    # Header row
    header = f"{'Query':>8}"
    for mn, _ in model_defs:
        for mk in metric_keys:
            header += f" {mk}:{mn[:12]:>12}"
    print(header)
    print("-" * 40 * (len(model_defs) + 1))

    for qid in sorted(all_results.get(model_defs[0][0], {})):
        row = f"{qid:>8}"
        for mn, _ in model_defs:
            pq = all_results.get(mn, {}).get(qid, {})
            for mk in metric_keys:
                val = pq.get(mk, 0)
                row += f" {val:>20.4f}"
        print(row)

    print("-" * 40 * (len(model_defs) + 1))

    # Summary: average across queries
    print(f"{'AVG':>8}", end="")
    for mn, _ in model_defs:
        for mk in metric_keys:
            vals = [
                all_results.get(mn, {}).get(qid, {}).get(mk, 0)
                for qid in sorted(all_results.get(mn, {}))
            ]
            avg = np.mean(vals) if vals else 0
            print(f" {avg:>20.4f}", end="")
    print()

    print("=" * 40 * (len(model_defs) + 1))

    # Per-query best model
    print(f"\nBEST MODEL PER QUERY (by {metric_keys[0]}):")
    print("-" * 80)
    for qid in sorted(all_results.get(model_defs[0][0], {})):
        best_val = -1
        best_model = ""
        for mn, _ in model_defs:
            val = all_results.get(mn, {}).get(qid, {}).get(metric_keys[0], 0)
            if val > best_val:
                best_val = val
                best_model = mn
        print(f"  {qid:>8}: {best_model:<25}  {metric_keys[0]}={best_val:.4f}")

    # Save
    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(all_results, fh, indent=2)
        logger.info("Report saved to: %s", output_path)

    print()


if __name__ == "__main__":
    main()
