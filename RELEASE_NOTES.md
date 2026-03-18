## Release Notes

### v1.0.0

- End-to-end job matching pipeline:
  - Synthetic job generation (~8k postings)
  - Text preprocessing and corpus construction
  - Sentence-Transformers embeddings + FAISS index build/save/load
  - Keyword TF-IDF baseline
  - Lightweight feature-based reranking
  - Offline evaluation harness (Recall@k, MRR, nDCG@5) + iteration tracking
  - Latency benchmarking
- Deployment:
  - FastAPI service with `/search` endpoints
  - Dockerfile + docker-compose
  - MLflow experiment logging for metrics and artifacts
- Demo:
  - Streamlit UI calling the FastAPI service over HTTP

