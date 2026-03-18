from __future__ import annotations

from typing import List, Dict
import numpy as np


def recall_at_k(relevant: List[str], retrieved: List[str], k: int) -> float:
    if not relevant:
        return 0.0
    top_k = retrieved[:k]
    hits = len(set(relevant) & set(top_k))
    return hits / len(relevant)


def mrr(relevant: List[str], retrieved: List[str]) -> float:
    for rank, job_id in enumerate(retrieved, start=1):
        if job_id in relevant:
            return 1.0 / rank
    return 0.0


def ndcg_at_k(relevant: List[str], retrieved: List[str], k: int = 5) -> float:
    rel_set = set(relevant)
    gains = [1.0 if r in rel_set else 0.0 for r in retrieved[:k]]
    if not any(gains):
        return 0.0
    dcg = sum(g / np.log2(i + 2) for i, g in enumerate(gains))
    ideal_gains = sorted(gains, reverse=True)
    idcg = sum(g / np.log2(i + 2) for i, g in enumerate(ideal_gains))
    return dcg / idcg if idcg > 0 else 0.0


def summarize_metrics(rows: List[Dict]) -> Dict:
    def avg(key: str) -> float:
        return float(np.mean([r[key] for r in rows])) if rows else 0.0

    return {
        "Recall@1": avg("recall@1"),
        "Recall@3": avg("recall@3"),
        "Recall@5": avg("recall@5"),
        "MRR": avg("mrr"),
        "nDCG@5": avg("ndcg@5"),
    }

