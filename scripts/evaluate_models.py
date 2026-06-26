"""Evaluate retrieval models on the full argsme dataset.

Fits each model (BM25, TF-IDF) on the full corpus, runs all 50 queries,
and computes IR metrics (P@K, R@K, MAP, nDCG@K).
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# Ensure project root is on sys.path so we can import from src/
_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

from src.dataloader import ArgsMeDataset
from src.evaluation import evaluate_all
from src.preprocessing import nltk_pipeline
from src.representation import BM25Representation, TfidfRepresentation

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s"
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Model factory
# ---------------------------------------------------------------------------

MODEL_REGISTRY: Dict[str, Any] = {}


def register_model(name: str):
    """Decorator to register a model-building function."""

    def decorator(func):
        MODEL_REGISTRY[name] = func
        return func

    return decorator


@register_model("bm25_default")
def build_bm25_default() -> BM25Representation:
    """Build a default BM25 model."""
    return BM25Representation()


@register_model("bm25_1.2_0.5")
def build_bm25_1_2_0_5() -> BM25Representation:
    """BM25 with k1=1.2, b=0.5."""
    return BM25Representation(k1=1.2, b=0.5)


@register_model("bm25_2.0_0.8")
def build_bm25_2_0_0_8() -> BM25Representation:
    """BM25 with k1=2.0, b=0.8."""
    return BM25Representation(k1=2.0, b=0.8)


@register_model("tfidf_default")
def build_tfidf_default(max_features: int = 50000) -> TfidfRepresentation:
    """Build a default TF-IDF model."""
    return TfidfRepresentation(max_features=max_features)


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------


def run_evaluation(
    model_name: str,
    model: Any,
    dataset: ArgsMeDataset,
    max_features: int = 50000,
    top_k: int = 100,
) -> Dict[str, Any]:
    """Fit a model, run all queries, and evaluate.

    Parameters
    ----------
    model_name : str
        Human-readable model name.
    model : BaseRepresentation
        The retrieval model instance.
    dataset : ArgsMeDataset
        Dataset reader.
    max_features : int, default=50000
        Max vocabulary size for TF-IDF.
    top_k : int, default=100
        Number of results to retrieve per query.

    Returns
    -------
    Dict[str, Any]
        Evaluation results with metrics and timing info.
    """
    logger.info("=" * 60)
    logger.info("Evaluating model: %s", model_name)

    # ---- Load queries ----
    queries_df = dataset.load_queries()
    logger.info("Loaded %d queries", len(queries_df))

    # ---- Load qrels ----
    qrels_df = dataset.load_qrels(strategy="mean")
    logger.info("Loaded %d qrels rows", len(qrels_df))

    # ---- Fit model on full corpus (streaming) ----
    logger.info("Fitting model on full corpus (streaming from iter_docs) ...")
    fit_start = time.perf_counter()

    corpus_texts: List[str] = []
    doc_ids: List[str] = []
    for doc in dataset.iter_docs():
        text = dataset.build_index_text(doc)
        corpus_texts.append(text)
        doc_ids.append(doc["doc_id"])

    logger.info("Loaded %d documents", len(corpus_texts))
    model.fit(corpus_texts)
    fit_time = time.perf_counter() - fit_start
    logger.info("Fit time: %.3f sec", fit_time)

    # ---- Run queries ----
    logger.info("Running %d queries ...", len(queries_df))
    query_start = time.perf_counter()

    # Build a doc_id -> index mapping
    doc_id_to_idx: Dict[str, int] = {
        did: i for i, did in enumerate(doc_ids)
    }

    all_results: Dict[str, List[Tuple[str, float]]] = {}

    for _, q_row in queries_df.iterrows():
        qid = str(q_row["query_id"])
        query_text = q_row["title"]

        if isinstance(model, TfidfRepresentation):
            # For TF-IDF, compute query vector and cosine similarity
            q_vec = model.transform([query_text])[0]
            # Cosine similarity against all docs (sparse)
            doc_vecs = model.transform(
                corpus_texts, sparse_output=True
            )
            # Dot product (sparse @ dense)
            scores = doc_vecs.dot(q_vec).flatten()
            # L2 normalisation handled by TF-IDF's built-in norm
            # Sort descending
            top_indices = np.argsort(scores)[::-1][:top_k]
            results_list = [
                (doc_ids[int(idx)], float(scores[idx]))
                for idx in top_indices
            ]
        elif hasattr(model, "get_scores"):
            # BM25-style
            scores = model.transform([query_text])
            top_indices = np.argsort(scores[0])[::-1][:top_k]
            results_list = [
                (doc_ids[int(idx)], float(scores[0][idx]))
                for idx in top_indices
            ]
        else:
            # Fallback
            query_tokens = model._tokenizer(query_text)
            results_list = model.get_top_n(query_tokens, n=top_k)
            # Convert indices to string doc IDs
            results_list = [
                (doc_ids[int(idx)], float(score))
                for idx, score in results_list
            ]

        all_results[qid] = results_list

    query_time = time.perf_counter() - query_start
    logger.info("Query time: %.3f sec (%.4f sec/query)", query_time, query_time / len(queries_df))

    # ---- Evaluate ----
    logger.info("Computing metrics ...")
    metrics = evaluate_all(all_results, qrels_df, ks=(5, 10, 20))

    result = {
        "model": model_name,
        "fit_time_sec": round(fit_time, 3),
        "query_time_sec": round(query_time, 3),
        "avg_query_time_sec": round(query_time / len(queries_df), 5),
        "num_docs": len(corpus_texts),
        "num_queries": len(queries_df),
        "metrics": {k: round(v, 4) for k, v in metrics.items()},
    }

    logger.info("Results: %s", json.dumps(result["metrics"], indent=2))
    return result


def print_comparison(results: List[Dict[str, Any]]) -> None:
    """Print a comparison table of all evaluated models."""
    print("\n" + "=" * 120)
    header = (
        f"{'Model':<20} {'P@5':>7} {'P@10':>7} {'P@20':>7} "
        f"{'R@5':>7} {'R@10':>7} {'R@20':>7} "
        f"{'MAP':>7} {'nDCG@5':>8} {'nDCG@10':>8} {'nDCG@20':>8} "
        f"{'Fit(s)':>8}"
    )
    print(header)
    print("-" * 120)
    for r in results:
        m = r["metrics"]
        print(
            f"{r['model']:<20} "
            f"{m.get('P@5', 0):>7.4f} {m.get('P@10', 0):>7.4f} {m.get('P@20', 0):>7.4f} "
            f"{m.get('R@5', 0):>7.4f} {m.get('R@10', 0):>7.4f} {m.get('R@20', 0):>7.4f} "
            f"{m.get('MAP', 0):>7.4f} "
            f"{m.get('nDCG@5', 0):>8.4f} {m.get('nDCG@10', 0):>8.4f} {m.get('nDCG@20', 0):>8.4f} "
            f"{r['fit_time_sec']:>8.1f}"
        )
    print("=" * 120)
    print(f"Corpus docs: {results[0]['num_docs'] if results else 'N/A'}")
    print(f"Queries: {results[0]['num_queries'] if results else 'N/A'}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate retrieval models on argsme dataset."
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=["bm25_default"],
        help="Model names to evaluate (default: bm25_default). "
        "Available: " + ", ".join(MODEL_REGISTRY.keys()),
    )
    parser.add_argument(
        "--max-features",
        type=int,
        default=50000,
        help="Max vocabulary size for TF-IDF (default: 50000).",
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

    all_results: List[Dict[str, Any]] = []
    for model_name in args.models:
        if model_name not in MODEL_REGISTRY:
            logger.warning(
                "Unknown model '%s'. Skipping. Available: %s",
                model_name,
                list(MODEL_REGISTRY.keys()),
            )
            continue

        builder = MODEL_REGISTRY[model_name]
        if model_name.startswith("tfidf"):
            model = builder(max_features=args.max_features)
        else:
            model = builder()

        result = run_evaluation(
            model_name, model, dataset,
            max_features=args.max_features,
            top_k=args.top_k,
        )
        all_results.append(result)

    print_comparison(all_results)

    if args.output:
        output_path = Path(args.output)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(all_results, fh, indent=2)
        logger.info("Report saved to: %s", output_path)
    else:
        print(json.dumps(all_results, indent=2))


if __name__ == "__main__":
    main()
