from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd

from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.ml.metrics import recall_at_k, mrr, ndcg_at_k, summarize_metrics
from app.retrieval.search import SearchEngine
from app.retrieval.reranker import (
    LearnedReranker,
    compute_features_for_candidate,
    features_to_vector,
    FEATURE_NAMES,
)
from app.utils.io_utils import save_json, save_dataframe


def evaluate_method(
    engine: SearchEngine, eval_df: pd.DataFrame, method: str, top_k: int = 5
) -> Dict:
    rows: List[Dict] = []
    for _, row in eval_df.iterrows():
        qid = row["query_id"]
        query_text = row["query_text"]
        rel_raw = str(row["relevant_job_ids"])
        if ";" in rel_raw:
            relevant_ids = [r for r in rel_raw.split(";") if r]
        elif "," in rel_raw:
            relevant_ids = [r for r in rel_raw.split(",") if r]
        else:
            relevant_ids = [rel_raw] if rel_raw else []

        result = engine.search(query_text, top_k=top_k, method=method)  # type: ignore
        retrieved_ids = [r["job_id"] for r in result["results"]]

        metrics_row = {
            "query_id": qid,
            "method": method,
            "recall@1": recall_at_k(relevant_ids, retrieved_ids, 1),
            "recall@3": recall_at_k(relevant_ids, retrieved_ids, 3),
            "recall@5": recall_at_k(relevant_ids, retrieved_ids, 5),
            "mrr": mrr(relevant_ids, retrieved_ids),
            "ndcg@5": ndcg_at_k(relevant_ids, retrieved_ids, 5),
        }
        rows.append(metrics_row)
    summary = summarize_metrics(rows)
    return {"rows": rows, "summary": summary}


def run_offline_evaluation() -> None:
    settings = get_settings()
    logger = setup_logging("evaluate")

    eval_df = pd.read_csv(settings.eval_queries_path)
    engine = SearchEngine()

    # Train reranker on a train split; evaluate on held-out test split (no leakage)
    eval_df = eval_df.sample(frac=1.0, random_state=42).reset_index(drop=True)
    split = int(0.8 * len(eval_df))
    train_df = eval_df.iloc[:split].copy()
    test_df = eval_df.iloc[split:].copy()

    # Build training data from candidate pools (keyword + semantic)
    learned = LearnedReranker()
    jobs_df = engine.jobs_df.set_index("job_id")

    X_rows = []
    y_rows = []
    for _, row in train_df.iterrows():
        query_text = row["query_text"]
        rel_raw = str(row["relevant_job_ids"])
        relevant_ids = [r for r in rel_raw.split(";") if r] if ";" in rel_raw else [rel_raw]

        kw_candidates = engine.search(query_text, top_k=30, method="keyword")["results"]
        sem_candidates = engine.search(query_text, top_k=30, method="semantic")["results"]

        kw_scores = {c["job_id"]: float(c["score"]) for c in kw_candidates}
        sem_scores = {c["job_id"]: float(c["score"]) for c in sem_candidates}
        pool_ids = set(kw_scores.keys()) | set(sem_scores.keys())

        for jid in pool_ids:
            if jid not in jobs_df.index:
                continue
            job_row = jobs_df.loc[jid]
            feats = compute_features_for_candidate(
                query_text=query_text,
                job_row=job_row,
                semantic_score=sem_scores.get(jid, 0.0),
                keyword_score=kw_scores.get(jid, 0.0),
            )
            X_rows.append(features_to_vector(feats))
            y_rows.append(1 if jid in relevant_ids else 0)

    if X_rows:
        import numpy as np

        X = np.vstack(X_rows)
        y = np.array(y_rows, dtype=int)
        learned.fit(X, y)
        logger.info("Trained lightweight reranker on %d candidates (%d features)", len(y), len(FEATURE_NAMES))

        # Reload into engine so reranked searches use it
        engine.learned_reranker = learned

    methods = ["keyword", "semantic", "reranked"]
    all_rows: List[Dict] = []
    summaries: Dict[str, Dict] = {}

    for m in methods:
        logger.info("Evaluating method %s", m)
        res = evaluate_method(engine, test_df, m, top_k=5)
        all_rows.extend(res["rows"])
        summaries[m] = res["summary"]

    summaries["_split"] = {"train_size": int(len(train_df)), "test_size": int(len(test_df))}

    results_df = pd.DataFrame(all_rows)
    metrics_dir = settings.output_dir / "metrics"
    metrics_dir.mkdir(parents=True, exist_ok=True)

    ab_path = metrics_dir / "ab_test_results.csv"
    save_dataframe(ab_path, results_df)

    # Query-level results pivot
    query_level_path = metrics_dir / "query_level_results.csv"
    save_dataframe(query_level_path, results_df)

    summary_path = metrics_dir / "evaluation_summary.json"
    save_json(summary_path, summaries)

    # Sample queries comparison
    examples_path = settings.output_dir / "examples" / "sample_queries_and_results.md"
    examples_path.parent.mkdir(parents=True, exist_ok=True)
    with examples_path.open("w", encoding="utf-8") as f:
        f.write("# Sample Queries: Baseline vs Semantic vs Reranked\n\n")
        for _, row in test_df.head(5).iterrows():
            qtext = row["query_text"]
            f.write(f"## Query: {qtext}\n\n")
            for m in methods:
                res = engine.search(qtext, top_k=5, method=m)  # type: ignore
                f.write(f"### Method: {m}\n\n")
                for r in res["results"]:
                    f.write(
                        f"- {r['job_id']} | {r['title']} | {r['company']} "
                        f"| score={r['score']:.4f}\n"
                    )
                f.write("\n")

    logger.info(
        "Saved evaluation summary to %s and detailed results to %s",
        summary_path.as_posix(),
        ab_path.as_posix(),
    )


if __name__ == "__main__":
    run_offline_evaluation()

