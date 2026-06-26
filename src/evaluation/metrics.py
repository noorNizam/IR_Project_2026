"""IR evaluation metrics operating on ranked result lists.

All functions operate on Python-native types (lists, dicts, sets) and
do not require dense score matrices.
"""

import math
from typing import Dict, List, Set, Tuple, Union

import numpy as np
import pandas as pd

# Type alias for document IDs — can be either integer indices or
# string identifiers.
DocId = Union[str, int]


def precision_at_k(
    retrieved: List[DocId], relevant: Set[DocId], k: int
) -> float:
    """Compute Precision@K.

    Parameters
    ----------
    retrieved : List[int]
        Ranked list of document IDs (indices).
    relevant : Set[int]
        Set of relevant document IDs.
    k : int
        Number of top results to consider.

    Returns
    -------
    float
        Precision@K, in [0, 1].  Returns 0.0 if *k* is 0 or the
        retrieved list is empty.
    """
    if k <= 0 or not retrieved:
        return 0.0
    top_k = retrieved[:k]
    if len(top_k) == 0:
        return 0.0
    return sum(1 for doc_id in top_k if doc_id in relevant) / len(top_k)


def recall_at_k(
    retrieved: List[DocId],
    relevant: Set[DocId],
    k: int,
    total_relevant: int,
) -> float:
    """Compute Recall@K.

    Parameters
    ----------
    retrieved : List[int]
        Ranked list of document IDs.
    relevant : Set[int]
        Set of relevant document IDs.
    k : int
        Number of top results to consider.
    total_relevant : int
        Total number of relevant documents for the query.  Must be >= 1.

    Returns
    -------
    float
        Recall@K, in [0, 1].  Returns 0.0 if *k* is 0 or *total_relevant*
        is 0.
    """
    if k <= 0 or total_relevant <= 0 or not retrieved:
        return 0.0
    top_k = retrieved[:k]
    count = sum(1 for doc_id in top_k if doc_id in relevant)
    return count / total_relevant


def average_precision(retrieved: List[DocId], relevant: Set[DocId]) -> float:
    """Compute Average Precision (AP) for a single query.

    AP is the mean of precision values at each rank where a relevant
    document is found.

    Parameters
    ----------
    retrieved : List[int]
        Ranked list of document IDs.
    relevant : Set[int]
        Set of relevant document IDs.

    Returns
    -------
    float
        Average Precision, in [0, 1].  Returns 0.0 if no relevant
        documents are in the retrieved set.
    """
    if not retrieved or not relevant:
        return 0.0

    hits = 0.0
    sum_precisions = 0.0
    for rank, doc_id in enumerate(retrieved, start=1):
        if doc_id in relevant:
            hits += 1.0
            sum_precisions += hits / rank

    if hits == 0:
        return 0.0
    return sum_precisions / len(relevant)


def map_score(
    results: Dict[str, List[DocId]],
    qrels: Dict[str, Set[DocId]],
) -> float:
    """Compute Mean Average Precision (MAP) across multiple queries.

    Parameters
    ----------
    results : Dict[str, List[int]]
        Mapping from query ID to ranked list of document IDs.
    qrels : Dict[str, Set[int]]
        Mapping from query ID to set of relevant document IDs.

    Returns
    -------
    float
        MAP score, in [0, 1].  Returns 0.0 if no queries have results.
    """
    if not results:
        return 0.0

    total_ap = 0.0
    num_queries = 0
    for qid, retrieved in results.items():
        relevant = qrels.get(qid, set())
        total_ap += average_precision(retrieved, relevant)
        num_queries += 1

    if num_queries == 0:
        return 0.0
    return total_ap / num_queries


def ndcg_at_k(
    retrieved: List[DocId],
    relevance_scores: Dict[DocId, float],
    k: int,
) -> float:
    """Compute Normalised Discounted Cumulative Gain (nDCG@K).

    Parameters
    ----------
    retrieved : List[int]
        Ranked list of document IDs.
    relevance_scores : Dict[int, float]
        Mapping from document ID to its relevance grade (float).
    k : int
        Rank cutoff.

    Returns
    -------
    float
        nDCG@K, in [0, 1].  Returns 0.0 if no documents have positive
        relevance or if *k* is 0.
    """
    if k <= 0 or not retrieved:
        return 0.0

    top_k = retrieved[:k]
    if not top_k:
        return 0.0

    # DCG
    dcg = 0.0
    for rank, doc_id in enumerate(top_k, start=1):
        rel = relevance_scores.get(doc_id, 0.0)
        dcg += (2**rel - 1) / math.log2(rank + 1)

    # IDCG: ideal ranking by relevance score
    ideal_relevances = sorted(
        [relevance_scores.get(doc_id, 0.0) for doc_id in top_k],
        reverse=True,
    )
    idcg = 0.0
    for rank, rel in enumerate(ideal_relevances, start=1):
        idcg += (2**rel - 1) / math.log2(rank + 1)

    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def mean_ndcg_at_k(
    results: Dict[str, List[DocId]],
    qrels: Dict[str, Dict[DocId, float]],
    k: int,
) -> float:
    """Compute Mean nDCG@K across multiple queries.

    Parameters
    ----------
    results : Dict[str, List[int]]
        Mapping from query ID to ranked list of document IDs.
    qrels : Dict[str, Dict[int, float]]
        Mapping from query ID to a dict of ``{doc_id: relevance}``.
    k : int
        Rank cutoff.

    Returns
    -------
    float
        Mean nDCG@K, in [0, 1].
    """
    if not results:
        return 0.0

    total_ndcg = 0.0
    num_queries = 0
    for qid, retrieved in results.items():
        scores = qrels.get(qid, {})
        total_ndcg += ndcg_at_k(retrieved, scores, k)
        num_queries += 1

    if num_queries == 0:
        return 0.0
    return total_ndcg / num_queries


def evaluate_all(
    results: Dict[str, List[Tuple[DocId, float]]],
    qrels_df: pd.DataFrame,
    ks: Tuple[int, ...] = (5, 10, 20),
) -> Dict[str, float]:
    """Compute a comprehensive set of IR metrics.

    Given a dict of ranked results (document IDs with scores) and a
    qrels DataFrame, compute P@K, R@K, MAP, and nDCG@K for each K.

    Parameters
    ----------
    results : Dict[str, List[Tuple[DocId, float]]]
        Mapping from query ID to ranked list of ``(doc_id, score)``
        tuples.  Doc IDs may be integers (corpus indices) or strings
        (original document IDs).  They must match the type used in the
        *qrels_df*.
    qrels_df : pd.DataFrame
        DataFrame with columns ``query_id``, ``doc_id``, ``relevance``.
        Must contain at least these three columns.
    ks : Tuple[int, ...], default=(5, 10, 20)
        Rank cutoffs to evaluate.

    Returns
    -------
    Dict[str, float]
        Dictionary mapping metric names to their values, e.g.::

            {
                "P@5": 0.42, "R@5": 0.18,
                "P@10": 0.35, "R@10": 0.25,
                "P@20": 0.28, "R@20": 0.32,
                "MAP": 0.31,
                "nDCG@5": 0.45, "nDCG@10": 0.40, "nDCG@20": 0.38,
                "num_queries": 50,
            }
    """
    # Validate qrels_df
    required_cols = {"query_id", "doc_id", "relevance"}
    if not required_cols.issubset(qrels_df.columns):
        raise ValueError(
            f"qrels_df must contain columns {required_cols}, "
            f"got {set(qrels_df.columns)}"
        )

    # Build per-query data structures from qrels.
    # We normalise doc IDs to a consistent type for comparison:
    #   - string IDs are used as-is
    #   - integer IDs are kept as int
    qrels_relevant: Dict[str, Set[DocId]] = {}
    qrels_scores: Dict[str, Dict[DocId, float]] = {}
    qrels_total_relevant: Dict[str, int] = {}

    for qid, group in qrels_df.groupby("query_id"):
        qid_str = str(qid)
        relevant_set: Set[DocId] = set()
        scores_dict: Dict[DocId, float] = {}
        for _, row in group.iterrows():
            doc_id: DocId = row["doc_id"]
            rel = row["relevance"]
            relevant_set.add(doc_id)
            scores_dict[doc_id] = rel
        qrels_relevant[qid_str] = relevant_set
        qrels_scores[qid_str] = scores_dict
        qrels_total_relevant[qid_str] = len(relevant_set)

    # Build results as list of doc IDs (extract from tuples)
    results_doc_ids: Dict[str, List[DocId]] = {}
    for qid, ranked_list in results.items():
        qid_str = str(qid)
        doc_ids_list: List[DocId] = []
        for doc_id, _score in ranked_list:
            doc_ids_list.append(doc_id)
        results_doc_ids[qid_str] = doc_ids_list

    # Compute metrics
    metrics: Dict[str, float] = {}

    for k in ks:
        p_at_k_values = []
        r_at_k_values = []
        for qid in results_doc_ids:
            retrieved = results_doc_ids[qid]
            relevant = qrels_relevant.get(qid, set())
            total_rel = qrels_total_relevant.get(qid, 0)
            p_at_k_values.append(precision_at_k(retrieved, relevant, k))
            r_at_k_values.append(
                recall_at_k(retrieved, relevant, k, total_rel)
                if total_rel > 0
                else 0.0
            )

        metrics[f"P@{k}"] = float(np.mean(p_at_k_values)) if p_at_k_values else 0.0
        metrics[f"R@{k}"] = float(np.mean(r_at_k_values)) if r_at_k_values else 0.0

    metrics["MAP"] = map_score(results_doc_ids, qrels_relevant)

    for k in ks:
        metrics[f"nDCG@{k}"] = mean_ndcg_at_k(
            results_doc_ids, qrels_scores, k
        )

    metrics["num_queries"] = float(len(results))

    return metrics
