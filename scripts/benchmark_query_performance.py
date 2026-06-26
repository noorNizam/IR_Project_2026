"""Benchmark query performance: with vs without inverted index."""
import math
import time
import json
from pathlib import Path
from typing import Dict, List, Set, Tuple

import sys

PROJ = Path(__file__).resolve().parent.parent
if str(PROJ) not in sys.path:
    sys.path.insert(0, str(PROJ))

from src.dataloader import ArgsMeDataset
from src.representation import BM25Representation
from src.indexing import InvertedIndex, load_index
from src.preprocessing import nltk_pipeline

K1, B = 1.5, 0.75


def score_via_index(terms: List[str], doc_id: int, idx: InvertedIndex) -> float:
    s, doc_len = 0.0, idx.doc_lengths[doc_id]
    N, avgdl = idx.doc_count, idx.avgdl
    for t in terms:
        tf = idx.term_frequency(t, doc_id)
        if tf == 0:
            continue
        df = idx.doc_frequency(t)
        idf = math.log((N - df + 0.5) / (df + 0.5) + 1.0)
        s += idf * (tf * (K1 + 1)) / (tf + K1 * (1 - B + B * doc_len / avgdl))
    return s


def main():
    data_dir = PROJ / "argsme_touche2022"
    index_path = PROJ / "data" / "index" / "inverted_index.irix"
    out_dir = PROJ / "reports"
    out_dir.mkdir(exist_ok=True)

    dataset = ArgsMeDataset(data_dir)
    queries = dataset.load_queries()["title"].tolist()[:10]
    pipe = nltk_pipeline()

    report: Dict = {}

    # ── Without index ──
    print("=== WITHOUT INDEX ===")
    t0 = time.perf_counter()
    texts = [dataset.build_index_text(d) for d in dataset.iter_docs()]
    print(f"  Load texts: {time.perf_counter() - t0:.1f}s")

    t0 = time.perf_counter()
    bm25 = BM25Representation(k1=K1, b=B)
    bm25.fit(texts)
    setup_wo = time.perf_counter() - t0
    print(f"  Fit BM25:   {setup_wo:.1f}s")
    del texts

    without_times: List[float] = []
    without_ranked: List[Dict[int, float]] = []
    for q in queries:
        tokens = bm25._tokenizer(q)
        t0 = time.perf_counter()
        results = bm25.get_top_n(tokens, n=10)
        elapsed = time.perf_counter() - t0
        without_times.append(elapsed)
        without_ranked.append({d: s for d, s in results})
        print(f"  [{elapsed:.4f}s] {q[:50]}")

    avg_wo = sum(without_times) / len(without_times)
    print(f"  Avg: {avg_wo:.5f}s  (365408 docs scored)\n")

    # ── With index ──
    print("=== WITH INDEX ===")
    t0 = time.perf_counter()
    idx = load_index(index_path)
    setup_w = time.perf_counter() - t0
    print(f"  Load index: {setup_w:.1f}s")

    with_times: List[float] = []
    with_ranked: List[Dict[int, float]] = []
    candidates_list: List[int] = []
    for q in queries:
        terms = pipe.process(q)
        unique = list(set(terms))
        cand: Set[int] = set()
        for t in unique:
            cand.update(idx.get_postings(t))
        t0 = time.perf_counter()
        scored = [(d, score_via_index(unique, d, idx)) for d in cand]
        scored.sort(key=lambda x: (-x[1], x[0]))
        elapsed = time.perf_counter() - t0
        with_times.append(elapsed)
        with_ranked.append({d: s for d, s in scored[:10]})
        candidates_list.append(len(cand))
        print(f"  [{elapsed:.4f}s] {q[:50]}  ({len(cand):,} candidates)")

    avg_w = sum(with_times) / len(with_times)
    avg_c = sum(candidates_list) / len(candidates_list)
    print(f"  Avg: {avg_w:.5f}s  (~{avg_c:,.0f} candidates)\n")

    # ── Comparison ──
    speedup = avg_wo / avg_w if avg_w > 0 else 0
    total_overlap = 0

    print("=== RESULTS ===")
    h = "Metric", "Without", "With"
    print(f"{h[0]:40} {h[1]:>12} {h[2]:>12}")
    print("-" * 64)
    print(f"{'Setup time':40} {setup_wo:>10.2f}s {setup_w:>10.2f}s")
    print(f"{'Avg query time':40} {avg_wo:>10.5f}s {avg_w:>10.5f}s")
    print(f"{'Speedup':40} {'':>12} {speedup:>10.2f}x")
    print(f"{'Avg docs scored':40} {365408:>12,} {avg_c:>12,.0f}")
    print()

    print(f"{'Query':42} {'NoIdx(s)':>10} {'Idx(s)':>10} {'Cands':>8} {'Top5':>6}")
    print("-" * 76)
    for i, q in enumerate(queries):
        ql = q[:40] + ".." if len(q) > 42 else q
        w5 = set(list(without_ranked[i].keys())[:5])
        i5 = set(list(with_ranked[i].keys())[:5])
        ov = len(w5 & i5)
        total_overlap += ov
        print(f"{ql:42} {without_times[i]:>10.4f} {with_times[i]:>10.4f} {candidates_list[i]:>8,} {ov:>4}/5")

    print(f"\nAvg Top-5 overlap: {total_overlap / len(queries):.1f}/5")
    print(f"Speedup: {speedup:.2f}x")

    # Save report
    report["setup_time_sec"] = {"without": round(setup_wo, 2), "with": round(setup_w, 2)}
    report["avg_query_time_sec"] = {"without": round(avg_wo, 5), "with": round(avg_w, 5)}
    report["speedup_x"] = round(speedup, 2)
    report["avg_candidates"] = round(avg_c)
    report["per_query"] = [
        {
            "query": q,
            "without_time_sec": round(wt, 5),
            "with_time_sec": round(wi, 5),
            "candidates": nc,
            "top5_overlap": len(
                set(list(without_ranked[i].keys())[:5])
                & set(list(with_ranked[i].keys())[:5])
            ),
        }
        for i, (q, wt, wi, nc) in enumerate(
            zip(queries, without_times, with_times, candidates_list)
        )
    ]
    rpath = out_dir / "query_benchmark.json"
    with open(rpath, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\nReport: {rpath}")


if __name__ == "__main__":
    main()
