"""Evaluate ALL retrieval models on the full argsme dataset.

Extends evaluate_models.py with embedding and hybrid models.
Registers BM25, TF-IDF, Embedding (Word2Vec), SerialHybrid, and
ParallelHybrid variants, then runs them all under one roof.
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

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

MODEL_REGISTRY: Dict[str, Any] = {}


def register_model(name: str):
    def decorator(func):
        MODEL_REGISTRY[name] = func
        return func
    return decorator


# ---------------------------------------------------------------------------
# Model builders
# ---------------------------------------------------------------------------


@register_model("bm25_default")
def build_bm25_default() -> BM25Representation:
    return BM25Representation()


@register_model("bm25_1.2_0.5")
def build_bm25_1_2_0_5() -> BM25Representation:
    return BM25Representation(k1=1.2, b=0.5)


@register_model("bm25_2.0_0.8")
def build_bm25_2_0_0_8() -> BM25Representation:
    return BM25Representation(k1=2.0, b=0.8)


@register_model("tfidf_default")
def build_tfidf_default() -> TfidfRepresentation:
    return TfidfRepresentation(max_features=50000)


@register_model("embedding_word2vec")
def build_embedding_word2vec() -> EmbeddingRepresentation:
    return EmbeddingRepresentation(
        encoder="word2vec",
        tokenizer=nltk_pipeline().process,
    )


@register_model("serial_hybrid_bm25_w2v")
def build_serial_hybrid_bm25_w2v() -> SerialHybridRepresentation:
    first = BM25Representation()
    second = EmbeddingRepresentation(
        encoder="word2vec",
        tokenizer=nltk_pipeline().process,
    )
    return SerialHybridRepresentation(
        name="serial_hybrid_bm25_w2v",
        first_stage=first,
        second_stage=second,
        top_n=200,
    )


@register_model("parallel_hybrid_rrf")
def build_parallel_hybrid_rrf() -> ParallelHybridRepresentation:
    models = [
        TfidfRepresentation(max_features=50000),
        BM25Representation(),
        EmbeddingRepresentation(
            encoder="word2vec",
            tokenizer=nltk_pipeline().process,
        ),
    ]
    return ParallelHybridRepresentation(
        name="parallel_hybrid_rrf",
        models=models,
        fusion_method="rrf",
    )


@register_model("parallel_hybrid_combsum")
def build_parallel_hybrid_combsum() -> ParallelHybridRepresentation:
    models = [
        TfidfRepresentation(max_features=50000),
        BM25Representation(),
        EmbeddingRepresentation(
            encoder="word2vec",
            tokenizer=nltk_pipeline().process,
        ),
    ]
    return ParallelHybridRepresentation(
        name="parallel_hybrid_combsum",
        models=models,
        fusion_method="combsum",
    )


@register_model("parallel_hybrid_combmnz")
def build_parallel_hybrid_combmnz() -> ParallelHybridRepresentation:
    models = [
        TfidfRepresentation(max_features=50000),
        BM25Representation(),
        EmbeddingRepresentation(
            encoder="word2vec",
            tokenizer=nltk_pipeline().process,
        ),
    ]
    return ParallelHybridRepresentation(
        name="parallel_hybrid_combmnz",
        models=models,
        fusion_method="combmnz",
    )


@register_model("serial_hybrid_tfidf_w2v")
def build_serial_hybrid_tfidf_w2v() -> SerialHybridRepresentation:
    first = TfidfRepresentation(max_features=50000)
    second = EmbeddingRepresentation(
        encoder="word2vec",
        tokenizer=nltk_pipeline().process,
    )
    return SerialHybridRepresentation(
        name="serial_hybrid_tfidf_w2v",
        first_stage=first,
        second_stage=second,
        top_n=200,
    )


# ---------------------------------------------------------------------------
# Evaluation runner
# ---------------------------------------------------------------------------


def run_evaluation(
    model_name: str,
    model: Any,
    dataset: ArgsMeDataset,
    top_k: int = 100,
) -> Dict[str, Any]:
    """Fit a model, run all queries, and evaluate.

    Works with both .transform()-based models (BM25, TF-IDF, Embedding)
    and .retrieve()-based models (SerialHybrid, ParallelHybrid).

    Parameters
    ----------
    model_name : str
        Human-readable model name.
    model : Any
        The retrieval model instance.
    dataset : ArgsMeDataset
        Dataset reader.
    top_k : int, default=100
        Number of results to retrieve per query.

    Returns
    -------
    Dict[str, Any]
        Evaluation results with metrics and timing info.
    """
    logger.info("=" * 60)
    logger.info("Evaluating model: %s", model_name)

    queries_df = dataset.load_queries()
    logger.info("Loaded %d queries", len(queries_df))

    qrels_df = dataset.load_qrels(strategy="mean")
    logger.info("Loaded %d qrels rows", len(qrels_df))

    # ---- Fit model on full corpus ----
    logger.info("Fitting model on full corpus (streaming) ...")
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
    logger.info(
        "Query time: %.3f sec (%.4f sec/query)",
        query_time,
        query_time / len(queries_df),
    )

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
    print("\n" + "=" * 130)
    header = (
        f"{'Model':<30} {'P@5':>7} {'P@10':>7} {'P@20':>7} "
        f"{'R@5':>7} {'R@10':>7} {'R@20':>7} "
        f"{'MAP':>7} {'nDCG@5':>8} {'nDCG@10':>8} {'nDCG@20':>8} "
        f"{'Fit(s)':>8}"
    )
    print(header)
    print("-" * 130)
    for r in results:
        m = r["metrics"]
        print(
            f"{r['model']:<30} "
            f"{m.get('P@5', 0):>7.4f} {m.get('P@10', 0):>7.4f} {m.get('P@20', 0):>7.4f} "
            f"{m.get('R@5', 0):>7.4f} {m.get('R@10', 0):>7.4f} {m.get('R@20', 0):>7.4f} "
            f"{m.get('MAP', 0):>7.4f} "
            f"{m.get('nDCG@5', 0):>8.4f} {m.get('nDCG@10', 0):>8.4f} {m.get('nDCG@20', 0):>8.4f} "
            f"{r['fit_time_sec']:>8.1f}"
        )
    print("=" * 130)
    print(f"Corpus docs: {results[0]['num_docs'] if results else 'N/A'}")
    print(f"Queries: {results[0]['num_queries'] if results else 'N/A'}\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Evaluate ALL retrieval models on argsme dataset."
    )
    parser.add_argument(
        "--models",
        type=str,
        nargs="+",
        default=list(MODEL_REGISTRY.keys()),
        help="Model names to evaluate (default: all). "
        "Available: " + ", ".join(MODEL_REGISTRY.keys()),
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
        model = builder()
        result = run_evaluation(
            model_name, model, dataset, top_k=args.top_k,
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
