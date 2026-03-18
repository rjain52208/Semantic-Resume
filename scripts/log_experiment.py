from __future__ import annotations

import json

from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.ml.mlflow_utils import log_run


def main() -> None:
    settings = get_settings()
    logger = setup_logging("log_experiment")

    metrics_dir = settings.output_dir / "metrics"
    eval_summary_path = metrics_dir / "evaluation_summary.json"
    latency_summary_path = metrics_dir / "latency_summary.json"
    index_summary_path = metrics_dir / "index_summary.json"

    if not eval_summary_path.exists() or not latency_summary_path.exists():
        logger.error("Evaluation or latency summaries not found. Run evaluation and benchmark first.")
        return

    with eval_summary_path.open("r", encoding="utf-8") as f:
        eval_summary = json.load(f)
    with latency_summary_path.open("r", encoding="utf-8") as f:
        latency_summary = json.load(f)
    index_summary = {}
    if index_summary_path.exists():
        with index_summary_path.open("r", encoding="utf-8") as f:
            index_summary = json.load(f)

    # Flatten key metrics for logging, sanitizing names for MLflow
    metrics = {}
    for method, vals in eval_summary.items():
        for mk, mv in vals.items():
            safe_mk = mk.replace("@", "_at_")
            metrics[f"{method}_{safe_mk}"] = float(mv)
    for method, vals in latency_summary.items():
        for mk, mv in vals.items():
            metrics[f"{method}_{mk}"] = float(mv)

    params = {
        "embedding_model": index_summary.get("embedding_model", settings.embedding_model_name),
        "corpus_size": index_summary.get("corpus_size", 0),
        "embedding_dim": index_summary.get("embedding_dim", 0),
    }

    artifacts = [
        eval_summary_path,
        latency_summary_path,
        index_summary_path,
        metrics_dir / "ab_test_results.csv",
        metrics_dir / "query_level_results.csv",
        settings.output_dir / "examples" / "sample_queries_and_results.md",
    ]

    run_id = log_run(params=params, metrics=metrics, artifacts=artifacts)
    logger.info("Logged MLflow run with id %s", run_id)

    usage_note = settings.output_dir / "logs" / "mlflow_usage.txt"
    usage_note.parent.mkdir(parents=True, exist_ok=True)
    with usage_note.open("w", encoding="utf-8") as f:
        f.write(
            "To start MLflow UI:\n"
            "  mlflow ui --backend-store-uri mlruns --port 5000\n\n"
            f"Last run id: {run_id}\n"
        )


if __name__ == "__main__":
    main()

