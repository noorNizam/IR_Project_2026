"""Generate all charts for the R8 evaluation report.

Reads ``reports/eval_all_models.json`` (and optionally
``reports/eval_per_query.json``) and produces PNG chart images in
``reports/charts/``.
"""

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

_proj_root = Path(__file__).resolve().parent.parent
if str(_proj_root) not in sys.path:
    sys.path.insert(0, str(_proj_root))

REPORTS_DIR = _proj_root / "reports"
CHARTS_DIR = REPORTS_DIR / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "figure.dpi": 150,
    "font.size": 10,
    "axes.titlesize": 12,
    "axes.labelsize": 10,
    "legend.fontsize": 8,
    "figure.figsize": (10, 5),
})


def load_data() -> List[Dict[str, Any]]:
    path = REPORTS_DIR / "eval_all_models.json"
    if not path.exists():
        print(f"ERROR: {path} not found. Run r8_run_evaluation.py first.")
        sys.exit(1)
    with open(path) as f:
        return json.load(f)


def short_name(name: str) -> str:
    """Short display labels."""
    mapping = {
        "bm25_default": "BM25 (1.5, 0.75)",
        "bm25_1.2_0.5": "BM25 (1.2, 0.5)",
        "bm25_2.0_0.8": "BM25 (2.0, 0.8)",
        "tfidf_default": "TF-IDF",
        "embedding_word2vec": "Embedding (W2V)",
        "serial_hybrid_bm25_w2v": "Serial BM25→W2V",
        "serial_hybrid_tfidf_w2v": "Serial TF-IDF→W2V",
        "parallel_hybrid_rrf": "Parallel RRF",
        "parallel_hybrid_combsum": "Parallel CombSUM",
        "parallel_hybrid_combmnz": "Parallel CombMNZ",
    }
    return mapping.get(name, name)


def get_all_models(data: List[Dict]) -> List[Dict]:
    return data


def _metric(data: List[Dict], name: str) -> List[float]:
    return [m["metrics"].get(name, 0) for m in data]


# ---------------------------------------------------------------------------
# Chart 1: MAP comparison (bar chart)
# ---------------------------------------------------------------------------

def chart_map(data: List[Dict]) -> str:
    labels = [short_name(m["model"]) for m in data]
    values = _metric(data, "MAP")
    colors = plt.cm.tab10(np.linspace(0, 1, len(labels)))

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(labels)), values, color=colors, edgecolor="gray", linewidth=0.5)
    ax.set_xticks(range(len(labels)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MAP")
    ax.set_title("Mean Average Precision by Model")
    ax.set_ylim(0, max(values) * 1.25 + 0.02)

    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    path = CHARTS_DIR / "chart_map.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Chart 2: P@K + nDCG@K grouped bar chart (P@5, P@10, P@20, nDCG@5, nDCG@10, nDCG@20)
# ---------------------------------------------------------------------------

def chart_precision_ndcg(data: List[Dict]) -> str:
    labels = [short_name(m["model"]) for m in data]
    metrics_to_plot = ["P@5", "P@10", "P@20", "nDCG@5", "nDCG@10", "nDCG@20"]
    x = np.arange(len(labels))
    width = 0.12

    fig, ax = plt.subplots(figsize=(14, 5))
    for i, met in enumerate(metrics_to_plot):
        vals = _metric(data, met)
        offset = (i - len(metrics_to_plot) / 2 + 0.5) * width
        ax.bar(x + offset, vals, width, label=met)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Score")
    ax.set_title("Precision and nDCG at Various Cutoffs")
    ax.legend(loc="upper right", fontsize=7)
    ax.set_ylim(0, 1.0)

    plt.tight_layout()
    path = CHARTS_DIR / "chart_precision_ndcg.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Chart 3: P@K curves (line chart K=5,10,20)
# ---------------------------------------------------------------------------

def chart_pk_curves(data: List[Dict]) -> str:
    ks = [5, 10, 20]
    fig, ax = plt.subplots(figsize=(10, 5))
    colors = plt.cm.tab10(np.linspace(0, 1, len(data)))

    for i, m in enumerate(data):
        vals = [m["metrics"].get(f"P@{k}", 0) for k in ks]
        ax.plot(ks, vals, marker="o", color=colors[i], label=short_name(m["model"]), linewidth=1.5)

    ax.set_xlabel("K")
    ax.set_ylabel("Precision@K")
    ax.set_title("Precision@K Curves by Model")
    ax.set_xticks(ks)
    ax.set_ylim(0, 1.0)
    ax.legend(loc="upper right", fontsize=7)

    plt.tight_layout()
    path = CHARTS_DIR / "chart_pk_curves.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Chart 4: Performance (fit time vs query time scatter)
# ---------------------------------------------------------------------------

def chart_performance(data: List[Dict]) -> str:
    fig, ax = plt.subplots(figsize=(10, 6))
    colors = plt.cm.tab10(np.linspace(0, 1, len(data)))

    for i, m in enumerate(data):
        ft = m["fit_time_sec"]
        qt = m["query_time_sec"]
        label = short_name(m["model"])
        ax.scatter(ft, qt, c=[colors[i]], s=80, label=label, zorder=5)
        ax.annotate(label, (ft, qt), textcoords="offset points",
                     xytext=(5, 5), fontsize=7)

    ax.set_xlabel("Fit Time (seconds)")
    ax.set_ylabel("Query Time (seconds, all 50 queries)")
    ax.set_title("Model Performance: Fit Time vs Query Time")
    ax.legend(loc="upper left", fontsize=7)

    plt.tight_layout()
    path = CHARTS_DIR / "chart_performance.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Chart 5: Recall@K bar chart
# ---------------------------------------------------------------------------

def chart_recall(data: List[Dict]) -> str:
    labels = [short_name(m["model"]) for m in data]
    metrics_to_plot = ["R@5", "R@10", "R@20"]
    x = np.arange(len(labels))
    width = 0.25

    fig, ax = plt.subplots(figsize=(12, 5))
    for i, met in enumerate(metrics_to_plot):
        vals = _metric(data, met)
        offset = (i - 1) * width
        ax.bar(x + offset, vals, width, label=met)

    ax.set_xticks(x)
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("Recall")
    ax.set_title("Recall at Various Cutoffs")
    ax.legend(loc="upper right")
    ax.set_ylim(0, max(_metric(data, "R@20")) * 1.3 + 0.01)

    plt.tight_layout()
    path = CHARTS_DIR / "chart_recall.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Chart 6: Per-query heatmap (last resort — use nDCG@10 across models)
# ---------------------------------------------------------------------------

def chart_per_query_heatmap() -> str:
    """Per-query nDCG@10 heatmap across key models."""
    pq_path = REPORTS_DIR / "eval_per_query.json"
    if not pq_path.exists():
        print("  Skipping per-query heatmap (eval_per_query.json not found)")
        return ""

    with open(pq_path) as f:
        pq_data = json.load(f)

    model_names = sorted(pq_data.keys())
    if not model_names:
        return ""

    qids = sorted(pq_data[model_names[0]].keys())
    if not qids:
        return ""

    n_models = len(model_names)
    n_queries = len(qids)
    matrix = np.zeros((n_queries, n_models))
    for j, mn in enumerate(model_names):
        for i, qid in enumerate(qids):
            matrix[i, j] = pq_data[mn].get(qid, {}).get("nDCG@10", 0)

    fig, ax = plt.subplots(figsize=(max(8, n_models * 1.5), max(6, n_queries * 0.4)))
    im = ax.imshow(matrix, aspect="auto", cmap="YlOrRd", vmin=0, vmax=1)

    ax.set_xticks(range(n_models))
    ax.set_xticklabels([short_name(mn) for mn in model_names], rotation=30, ha="right", fontsize=8)
    ax.set_yticks(range(n_queries))
    ax.set_yticklabels(qids, fontsize=7)
    ax.set_xlabel("Model")
    ax.set_ylabel("Query ID")
    ax.set_title("Per-Query nDCG@10 Across Models")

    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("nDCG@10")

    # Annotate cells
    for i in range(n_queries):
        for j in range(n_models):
            val = matrix[i, j]
            text_color = "white" if val > 0.5 else "black"
            ax.text(j, i, f"{val:.2f}", ha="center", va="center",
                    fontsize=6, color=text_color)

    plt.tight_layout()
    path = CHARTS_DIR / "chart_per_query_heatmap.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Chart 7: Before vs After Enhancements
# ---------------------------------------------------------------------------

def chart_before_after(data: List[Dict]) -> str:
    before_keys = {"bm25_default", "bm25_1.2_0.5", "bm25_2.0_0.8", "tfidf_default"}
    before_models = [m for m in data if m["model"] in before_keys]
    after_models = [m for m in data if m["model"] not in before_keys]
    before_models.sort(key=lambda m: m["metrics"].get("MAP", 0), reverse=True)
    after_models.sort(key=lambda m: m["metrics"].get("MAP", 0), reverse=True)

    all_models = before_models + after_models
    labels = [short_name(m["model"]) for m in all_models]
    map_vals = [m["metrics"].get("MAP", 0) for m in all_models]

    n_before = len(before_models)
    n_after = len(after_models)
    colors = [plt.cm.Blues(0.6)] * n_before + [plt.cm.Oranges(0.6)] * n_after

    fig, ax = plt.subplots(figsize=(12, 5))
    bars = ax.bar(range(len(all_models)), map_vals, color=colors, edgecolor="gray", linewidth=0.5)

    sep_x = n_before - 0.5
    ax.axvline(x=sep_x, color="gray", linestyle="--", linewidth=1)

    ax.set_xticks(range(len(all_models)))
    ax.set_xticklabels(labels, rotation=30, ha="right", fontsize=8)
    ax.set_ylabel("MAP")
    ax.set_title("Before vs After Enhancements — Mean Average Precision")
    ax.set_ylim(0, max(map_vals) * 1.35 + 0.02)

    ax.text(n_before / 2 - 0.5, max(map_vals) * 1.15, "Before\n(Basic Models)",
            ha="center", fontsize=10, fontweight="bold", color=plt.cm.Blues(0.6))
    ax.text(n_before + n_after / 2 - 0.5, max(map_vals) * 1.15, "After\n(Enhancements Added)",
            ha="center", fontsize=10, fontweight="bold", color=plt.cm.Oranges(0.6))

    for bar, val in zip(bars, map_vals):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.002,
                f"{val:.4f}", ha="center", va="bottom", fontsize=7)

    plt.tight_layout()
    path = CHARTS_DIR / "chart_before_after.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"  Saved {path}")
    return str(path)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    data = load_data()
    print(f"Loaded {len(data)} model results")

    print("Generating charts ...")
    chart_map(data)
    chart_precision_ndcg(data)
    chart_pk_curves(data)
    chart_recall(data)
    chart_performance(data)
    chart_per_query_heatmap()
    chart_before_after(data)

    print(f"\nAll charts saved to {CHARTS_DIR}/")


if __name__ == "__main__":
    main()
