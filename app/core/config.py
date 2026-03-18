import os
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv


BASE_DIR = Path(__file__).resolve().parents[2]
ENV_PATH = BASE_DIR / ".env"

if ENV_PATH.exists():
    load_dotenv(ENV_PATH)


class Settings:
    project_name: str = "Semantic Resume - Job Matching"

    data_dir: Path = BASE_DIR / os.getenv("DATA_DIR", "data")
    artifact_dir: Path = BASE_DIR / os.getenv("ARTIFACT_DIR", "data/artifacts")
    embeddings_dir: Path = BASE_DIR / os.getenv("EMBEDDINGS_DIR", "data/embeddings")
    eval_dir: Path = BASE_DIR / os.getenv("EVAL_DIR", "data/eval")
    output_dir: Path = BASE_DIR / os.getenv("OUTPUT_DIR", "outputs")

    raw_data_path: Path = data_dir / "raw" / "jobs.csv"
    processed_jobs_path: Path = data_dir / "processed" / "jobs_processed.csv"
    corpus_path: Path = data_dir / "processed" / "corpus.csv"

    job_embeddings_path: Path = embeddings_dir / "job_embeddings.npy"
    faiss_index_path: Path = artifact_dir / "faiss.index"
    id_mapping_path: Path = artifact_dir / "id_mapping.json"

    eval_queries_path: Path = eval_dir / "eval_queries.csv"

    embedding_model_name: str = os.getenv(
        "EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
    )

    api_host: str = os.getenv("API_HOST", "0.0.0.0")
    api_port: int = int(os.getenv("API_PORT", "8000"))

    mlflow_tracking_uri: str = os.getenv(
        "MLFLOW_TRACKING_URI", "http://localhost:5000"
    )
    mlflow_experiment_name: str = os.getenv(
        "MLFLOW_EXPERIMENT_NAME", "semantic_resume_job_matching"
    )


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    settings = Settings()
    # Ensure directories exist
    for p in [
        settings.data_dir,
        settings.artifact_dir,
        settings.embeddings_dir,
        settings.eval_dir,
        settings.output_dir,
    ]:
        p.mkdir(parents=True, exist_ok=True)
    return settings

