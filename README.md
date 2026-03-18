## Semantic Resume - Job Matching (NLP Search)

**Author**: Riddhi Jain

### Overview

Semantic Resume is a local, end-to-end **multi-method job matching system** that takes a resume-style summary or free-text query and returns the most relevant job descriptions using:

- **Keyword search** (TF-IDF baseline)
- **Semantic retrieval** (Sentence-Transformers embeddings + FAISS)
- **Lightweight reranking** (feature-based scoring over candidate results)

In the **Streamlit demo UI**, reranked matching is the primary showcased mode to provide the most practical demo experience.

It’s built to be **modular, reproducible, and demo-friendly** for interviews and GitHub.

### Business problem

Keyword search struggles when candidates describe experience in **paraphrases** (“containerization” vs “Docker”, “orchestration” vs “Kubernetes”), use **project narratives**, or omit exact job-title terms. Semantic retrieval helps match meaning rather than exact tokens, while reranking lets you add practical relevance signals (title/skill/domain alignment).

### What the project implements (end-to-end)

- **Dataset**: realistic synthetic job postings (~8,000) with structured fields and rich descriptions
- **Preprocessing**: normalization + creation of a retrieval corpus
- **Embeddings**: Sentence-Transformers encoding saved to disk
- **Vector index**: FAISS index + ID mapping saved to disk (reusable without recompute)
- **Retrieval methods**:
  - TF-IDF keyword baseline
  - Semantic search via FAISS
  - Feature-based reranking over a merged candidate pool
- **Evaluation**: offline harness with Recall@k, MRR, nDCG@5 plus iteration tracking
- **Latency benchmarking**: avg/median/p95 by method
- **Serving**: FastAPI endpoints for retrieval + metrics summary
- **Reproducibility**: MLflow logs configs/metrics/artifacts for runs
- **Demo**: Streamlit UI that calls the FastAPI service over HTTP

### Final supported project outcomes

This repo **truthfully supports**:

- Building and persisting a **semantic FAISS index** for ~8,000 job descriptions using Sentence-Transformers embeddings.
- Implementing and comparing **keyword vs semantic retrieval**, plus a lightweight reranking layer across multiple role domains.
- Running an **offline evaluation harness** (Recall@k, MRR, nDCG@5) and tracking experiment iterations.
- Measuring and saving **latency benchmarks** locally.
- Serving results via **FastAPI**, containerizing with **Docker**, and logging artifacts/metrics in **MLflow**.

This repo **does not claim** a specific large Recall@5 lift number (e.g., “65% → 82%”) unless you later add a human-labeled benchmark that supports it.

### Multi-domain relevance & demo positioning

The system is designed as a **multi-method, multi-domain job matcher**:

- It supports retrieval across domains such as **analytics/BI**, **software/ML/NLP**, **infra/cloud/DevOps**, and **security**.
- The **demo relevance is strongest** in representative domains where the intent heuristics and synthetic data are most aligned:
  - **Analytics / BI** (e.g., data analysts, product analysts, metric-focused roles)
  - **NLP / search / ML** (e.g., NLP engineers, retrieval & ranking roles)
  - **Security / monitoring** (e.g., SOC-style roles, incident response, threat detection)
- The project includes a general offline evaluation framework, but **strong universal ranking claims** (e.g., large Recall@k lifts across all domains) would require a **human-labeled benchmark** with clear relevance judgments.

### Tech stack

- Python, Pandas/NumPy
- Sentence-Transformers
- FAISS
- scikit-learn (TF-IDF baseline + lightweight reranker)
- FastAPI + Uvicorn
- MLflow
- Docker
- Streamlit (demo UI)
- pytest

### Architecture / workflow

1. Generate jobs → `data/raw/jobs.csv`
2. Preprocess → `data/processed/jobs_processed.csv` + `data/processed/corpus.csv`
3. Embed corpus → `data/embeddings/job_embeddings.npy`
4. Build FAISS index → `data/artifacts/faiss.index` + `data/artifacts/id_mapping.json`
5. Build TF-IDF baseline → `data/artifacts/keyword_vectorizer.joblib` + `data/artifacts/keyword_tfidf.joblib`
6. Evaluate → `outputs/metrics/evaluation_summary.json` + CSVs + examples markdown
7. Benchmark latency → `outputs/metrics/latency_summary.json` + CSV breakdown
8. Serve via FastAPI → `/search` endpoints
9. Demo UI via Streamlit → calls FastAPI over HTTP

### Folder structure

```
semantic-resume-job-matching/
  app/                 # API + retrieval + ML + utilities
  scripts/             # pipeline entrypoints
  data/                # generated data + saved artifacts (gitignored)
  outputs/             # metrics, logs, examples (partially gitignored)
  docker/              # Dockerfile + docker-compose
  tests/               # lightweight tests
  app_demo.py          # Streamlit demo UI
  requirements.txt
  .env.example
  README.md
```

### Data generation + preprocessing

- Generate ~8,000 job postings:

```bash
PYTHONPATH=. .venv/bin/python scripts/generate_jobs.py --num_jobs 8000
```

- Preprocess and build retrieval corpus:

```bash
PYTHONPATH=. .venv/bin/python -m app.retrieval.preprocess
```

### Embeddings + FAISS indexing

Build embeddings and FAISS artifacts:

```bash
PYTHONPATH=. .venv/bin/python scripts/build_index.py
```

Artifacts (generated locally):
- `data/embeddings/job_embeddings.npy`
- `data/artifacts/faiss.index`
- `data/artifacts/id_mapping.json`
- `outputs/metrics/index_summary.json`

### Keyword baseline + semantic retrieval + reranking

- **Keyword baseline**: TF-IDF via scikit-learn.
- **Semantic retrieval**: Sentence-Transformers query embedding → FAISS top-k.
- **Reranking**: merges candidates from keyword + semantic pools and scores with lightweight features (semantic score, keyword score, skill overlap, title similarity, domain/seniority alignment).

### Evaluation framework

Run offline evaluation (and write example comparisons):

```bash
PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py
```

Outputs:
- `outputs/metrics/evaluation_summary.json`
- `outputs/metrics/ab_test_results.csv`
- `outputs/metrics/query_level_results.csv`
- `outputs/examples/sample_queries_and_results.md`
- `outputs/metrics/iteration_tracking.csv`

### Latency benchmarking

```bash
PYTHONPATH=. .venv/bin/python scripts/benchmark_latency.py
```

Outputs:
- `outputs/metrics/latency_summary.json`
- `outputs/metrics/latency_breakdown.csv`

### FastAPI service

Start the API:

```bash
PYTHONPATH=. .venv/bin/uvicorn app.api.main:app --reload
```

Local URLs:
- FastAPI docs: `http://localhost:8000/docs`
- Health: `http://localhost:8000/health`

Endpoints:
- `POST /search`
- `POST /search/keyword`
- `POST /search/semantic`
- `POST /search/reranked`
- `GET /metrics/summary`

### Docker usage

From the `docker/` folder:

```bash
docker compose build
docker compose up
```

Then open `http://localhost:8000/docs`.

### MLflow usage

After running evaluation + latency:

```bash
PYTHONPATH=. .venv/bin/python scripts/log_experiment.py
```

To start the MLflow UI locally:

```bash
mlflow ui --backend-store-uri mlruns --port 5000
```

### How to run locally (step by step)

Backend setup:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Build data + artifacts:

```bash
PYTHONPATH=. .venv/bin/python scripts/generate_jobs.py --num_jobs 8000
PYTHONPATH=. .venv/bin/python -m app.retrieval.preprocess
PYTHONPATH=. .venv/bin/python scripts/build_index.py
PYTHONPATH=. .venv/bin/python scripts/run_evaluation.py
PYTHONPATH=. .venv/bin/python scripts/benchmark_latency.py
```

Start the API:

```bash
PYTHONPATH=. .venv/bin/uvicorn app.api.main:app --reload
```

### Demo UI (Streamlit)

With the API running, start the demo UI:

```bash
streamlit run app_demo.py --server.port=8501
```

Local URL:
- Demo UI: `http://localhost:8501`

Note: if `8501` is busy, Streamlit will pick the next available port.

### Example API usage

```bash
curl -X POST "http://localhost:8000/search" \
  -H "Content-Type: application/json" \
  -d '{
    "query_text": "Built ETL pipelines and dashboards using SQL and Python",
    "top_k": 5,
    "method": "reranked",
    "filters": { "domain": "analytics" }
  }'
```

Example response (shape):

```json
{
  "query": "Built ETL pipelines and dashboards using SQL and Python",
  "method": "reranked",
  "latency_ms": 123.4,
  "results": [
    {
      "job_id": "JOB-XXXXX",
      "title": "Mid Data Analyst",
      "company": "ExampleCo",
      "score": 0.00,
      "method": "reranked",
      "location": "Remote",
      "seniority": "Mid",
      "domain": "analytics",
      "snippet": "First 300 characters of full_description...",
      "matched_skills": ["SQL", "Power BI", "ETL pipelines"]
    }
  ]
}
```

### Tests

```bash
PYTHONPATH=. .venv/bin/pytest
```

### Recommended demo queries

These queries tend to show the system’s strengths well in the Streamlit UI:

- **Analytics / BI-style**
  - “Analyzed KPIs, created reports, and worked with stakeholders using Excel, SQL, and Tableau.”
- **NLP / retrieval / ranking**
  - “Worked on NLP retrieval systems, embeddings, nearest-neighbor search, ranking, and search APIs.”
- **Security / monitoring**
  - “Worked on incident response, alert triage, and reducing false positives in monitoring systems.”

### Resume-ready project summary

- Built a semantic search index for 8,000 job descriptions by cleaning text, generating sentence-transformer embeddings, and storing vectors in FAISS to support low-latency retrieval through reusable index and metadata artifacts.
- Developed keyword TF-IDF, semantic retrieval, and a lightweight feature-based reranking pipeline, along with an offline evaluation harness using Recall@k, MRR, and nDCG@5 to measure ranking behavior and track retrieval experiments over time.
- Deployed the system through FastAPI and Docker, and logged configurations, metrics, and artifacts in MLflow to make indexing, evaluation, and reranking experiments reproducible on new job data.

### Future improvements

- Add a small **human-labeled** benchmark (2–3 relevant jobs per query) to support stronger “ranking lift” claims.
- Add richer filters (employment type, salary band) and structured retrieval constraints.
- Explore approximate nearest neighbor indexes (e.g., IVF/HNSW) and batching for lower latency at larger corpora.
- Add a lightweight authentication layer and request logging for production use.

### Known limitations

- The job data is **synthetic**, so while it is structured and realistic enough for demos, it is not a production dataset.
- Relevance labels in the offline evaluation are **rule-based**, not human-labeled, so ranking metrics should be interpreted as indicative rather than definitive.
- Retrieval quality is **best in representative domains** (analytics/BI, NLP/search/ML, security/monitoring) and may be weaker for domains not as strongly represented in the synthetic generator.
- The reranker is intentionally lightweight (feature-based + simple model); it does not attempt to be a full production-grade learning-to-rank system.

### Screenshot / demo placeholder

- Add demo screenshots here:
  - Streamlit demo UI (results + filters)
  - FastAPI `/docs`
  - Example MLflow run page (metrics + artifacts)


