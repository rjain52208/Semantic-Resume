from app.core.logging_utils import setup_logging
from app.retrieval.faiss_index import build_faiss_index
from app.retrieval.preprocess import preprocess_jobs
from app.core.config import get_settings


def main() -> None:
    logger = setup_logging("build_index")
    settings = get_settings()
    logger.info("Starting index build pipeline")
    if not settings.corpus_path.exists():
        preprocess_jobs()
    build_faiss_index()
    logger.info("Index build pipeline completed")


if __name__ == "__main__":
    main()

