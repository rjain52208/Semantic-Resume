from app.core.logging_utils import setup_logging
from app.ml.build_eval_set import generate_eval_queries
from app.ml.evaluate import run_offline_evaluation
from app.retrieval.preprocess import preprocess_jobs
from app.retrieval.keyword_baseline import build_keyword_index
from app.retrieval.faiss_index import build_faiss_index
from app.core.config import get_settings
from app.retrieval.reranker import RERANKER_VERSION
from app.utils.io_utils import load_json
import pandas as pd


def main() -> None:
    logger = setup_logging("run_evaluation")
    settings = get_settings()
    logger.info("Preparing data and indexes for evaluation")
    if not settings.corpus_path.exists():
        preprocess_jobs()
    if not (settings.artifact_dir / "keyword_vectorizer.joblib").exists():
        build_keyword_index()
    if not settings.faiss_index_path.exists():
        build_faiss_index()
    if not settings.eval_queries_path.exists():
        generate_eval_queries()
    run_offline_evaluation()

    # Record this iteration's aggregate metrics
    metrics_dir = settings.output_dir / "metrics"
    eval_summary_path = metrics_dir / "evaluation_summary.json"
    latency_summary_path = metrics_dir / "latency_summary.json"
    if not eval_summary_path.exists() or not latency_summary_path.exists():
        return

    eval_summary = load_json(eval_summary_path)
    latency_summary = load_json(latency_summary_path) if latency_summary_path.exists() else {}

    row = {
        "corpus_version": "v2",
        "query_version": "v3_skill_intent_labels",
        "reranker_version": RERANKER_VERSION,
        "keyword_recall@1": eval_summary["keyword"]["Recall@1"],
        "keyword_recall@3": eval_summary["keyword"]["Recall@3"],
        "keyword_recall@5": eval_summary["keyword"]["Recall@5"],
        "semantic_recall@1": eval_summary["semantic"]["Recall@1"],
        "semantic_recall@3": eval_summary["semantic"]["Recall@3"],
        "semantic_recall@5": eval_summary["semantic"]["Recall@5"],
        "reranked_recall@1": eval_summary["reranked"]["Recall@1"],
        "reranked_recall@3": eval_summary["reranked"]["Recall@3"],
        "reranked_recall@5": eval_summary["reranked"]["Recall@5"],
        "keyword_MRR": eval_summary["keyword"]["MRR"],
        "semantic_MRR": eval_summary["semantic"]["MRR"],
        "reranked_MRR": eval_summary["reranked"]["MRR"],
        "keyword_nDCG@5": eval_summary["keyword"]["nDCG@5"],
        "semantic_nDCG@5": eval_summary["semantic"]["nDCG@5"],
        "reranked_nDCG@5": eval_summary["reranked"]["nDCG@5"],
        "keyword_avg_latency_ms": latency_summary.get("keyword", {}).get("avg_ms", 0.0),
        "semantic_avg_latency_ms": latency_summary.get("semantic", {}).get("avg_ms", 0.0),
        "reranked_avg_latency_ms": latency_summary.get("reranked", {}).get("avg_ms", 0.0),
    }

    iter_path = metrics_dir / "iteration_tracking.csv"
    if iter_path.exists():
        df = pd.read_csv(iter_path)
        df = pd.concat([df, pd.DataFrame([row])], ignore_index=True)
    else:
        df = pd.DataFrame([row])
    df.to_csv(iter_path, index=False)


if __name__ == "__main__":
    main()

