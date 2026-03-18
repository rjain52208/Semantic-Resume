from app.core.config import get_settings
from app.retrieval.preprocess import preprocess_jobs
from app.retrieval.keyword_baseline import build_keyword_index, keyword_search
from app.retrieval.faiss_index import build_faiss_index, load_faiss_index
from app.retrieval.search import SearchEngine
from scripts.generate_jobs import main as generate_jobs_main


def setup_module(module):
    settings = get_settings()
    if not settings.raw_data_path.exists():
        generate_jobs_main(num_jobs=100)
    if not settings.corpus_path.exists():
        preprocess_jobs()
    if not (settings.artifact_dir / "keyword_vectorizer.joblib").exists():
        build_keyword_index()
    if not settings.faiss_index_path.exists():
        build_faiss_index()


def test_keyword_search_returns_results():
    results = keyword_search("data scientist", top_k=5)
    assert len(results) > 0
    assert results[0].job_id.startswith("JOB-")


def test_faiss_index_load_and_search():
    index, id_mapping = load_faiss_index()
    assert index.ntotal == len(id_mapping)


def test_search_engine_semantic():
    engine = SearchEngine()
    res = engine.search("machine learning engineer", top_k=5, method="semantic")
    assert res["results"]
    assert res["results"][0]["job_id"].startswith("JOB-")

