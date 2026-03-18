from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, Depends

from app.api.schemas import (
    SearchRequest,
    SearchResponse,
    SearchResultItem,
    MetricsSummary,
)
from app.api.dependencies import get_search_engine
from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.retrieval.search import SearchEngine
from app.utils.io_utils import load_json


logger = setup_logging("api")
app = FastAPI(title="Semantic Resume - Job Matching API")


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/search", response_model=SearchResponse)
def search(
    request: SearchRequest, engine: SearchEngine = Depends(get_search_engine)
) -> SearchResponse:
    filters = request.filters.dict(exclude_none=True) if request.filters else {}
    raw = engine.search(
        query_text=request.query_text,
        top_k=request.top_k,
        method=request.method,
        filters=filters,
    )
    items = [SearchResultItem(**r) for r in raw["results"]]
    return SearchResponse(
        query=raw["query"],
        method=raw["method"],
        latency_ms=raw["latency_ms"],
        results=items,
    )


@app.post("/search/keyword", response_model=SearchResponse)
def search_keyword(
    request: SearchRequest, engine: SearchEngine = Depends(get_search_engine)
) -> SearchResponse:
    request.method = "keyword"
    return search(request, engine)


@app.post("/search/semantic", response_model=SearchResponse)
def search_semantic(
    request: SearchRequest, engine: SearchEngine = Depends(get_search_engine)
) -> SearchResponse:
    request.method = "semantic"
    return search(request, engine)


@app.post("/search/reranked", response_model=SearchResponse)
def search_reranked(
    request: SearchRequest, engine: SearchEngine = Depends(get_search_engine)
) -> SearchResponse:
    request.method = "reranked"
    return search(request, engine)


@app.get("/metrics/summary", response_model=MetricsSummary)
def metrics_summary() -> MetricsSummary:
    settings = get_settings()
    eval_path = settings.output_dir / "metrics" / "evaluation_summary.json"
    latency_path = settings.output_dir / "metrics" / "latency_summary.json"
    evaluation = load_json(eval_path) if eval_path.exists() else {}
    latency = load_json(latency_path) if latency_path.exists() else {}
    return MetricsSummary(evaluation=evaluation, latency=latency)


if __name__ == "__main__":
    import uvicorn

    settings = get_settings()
    uvicorn.run(
        "app.api.main:app",
        host=settings.api_host,
        port=settings.api_port,
        reload=False,
    )

