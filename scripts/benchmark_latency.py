from __future__ import annotations

import csv
from statistics import mean, median
from time import perf_counter
from typing import Dict, List

import pandas as pd

from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.ml.build_eval_set import generate_eval_queries
from app.retrieval.preprocess import preprocess_jobs
from app.retrieval.keyword_baseline import build_keyword_index
from app.retrieval.faiss_index import build_faiss_index
from app.retrieval.search import SearchEngine
from app.utils.io_utils import save_json


def benchmark() -> None:
    settings = get_settings()
    logger = setup_logging("benchmark_latency")

    if not settings.corpus_path.exists():
        preprocess_jobs()
    if not (settings.artifact_dir / "keyword_vectorizer.joblib").exists():
        build_keyword_index()
    if not settings.faiss_index_path.exists():
        build_faiss_index()
    if not settings.eval_queries_path.exists():
        generate_eval_queries()

    eval_df = pd.read_csv(settings.eval_queries_path).head(50)
    engine = SearchEngine()

    methods = ["keyword", "semantic", "reranked"]
    records: List[Dict] = []

    for m in methods:
        for _, row in eval_df.iterrows():
            q = row["query_text"]
            start = perf_counter()
            res = engine.search(q, top_k=5, method=m)  # type: ignore
            elapsed_ms = (perf_counter() - start) * 1000.0
            records.append(
                {
                    "method": m,
                    "query_id": row["query_id"],
                    "latency_ms": elapsed_ms,
                    "num_results": len(res["results"]),
                }
            )

    metrics_dir = settings.output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)
    csv_path = metrics_dir / "latency_breakdown.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)

    summary: Dict[str, Dict] = {}
    for m in methods:
        ms = [r["latency_ms"] for r in records if r["method"] == m]
        ms_sorted = sorted(ms)
        p95 = ms_sorted[int(0.95 * len(ms_sorted)) - 1] if ms_sorted else 0.0
        summary[m] = {
            "avg_ms": mean(ms) if ms else 0.0,
            "median_ms": median(ms) if ms else 0.0,
            "p95_ms": p95,
        }

    summary_path = metrics_dir / "latency_summary.json"
    save_json(summary_path, summary)

    logger.info(
        "Saved latency summary to %s and breakdown to %s",
        summary_path.as_posix(),
        csv_path.as_posix(),
    )


if __name__ == "__main__":
    benchmark()

