from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import List, Literal, Optional, Dict, Any

import faiss
import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.retrieval.embed import load_model
from app.retrieval.faiss_index import load_faiss_index
from app.retrieval.keyword_baseline import keyword_search
from app.retrieval.reranker import rerank_candidates, LearnedReranker
from app.utils.text_utils import normalize_text


SearchMethod = Literal["keyword", "semantic", "reranked"]


@dataclass
class SearchResult:
    job_id: str
    title: str
    company: str
    score: float
    method: SearchMethod
    location: str
    seniority: str
    domain: str
    snippet: str
    matched_skills: Optional[List[str]]


class SearchEngine:
    def __init__(self) -> None:
        settings = get_settings()
        self.settings = settings
        self.jobs_df: pd.DataFrame = pd.read_csv(settings.processed_jobs_path)

        self.model = load_model()
        self.faiss_index, self.id_mapping = load_faiss_index()
        self.id_mapping_inv = {
            int(idx): job_id for idx, job_id in self.id_mapping.items()
        }

        self.learned_reranker = LearnedReranker()
        self.learned_reranker.load_if_available()

    def _semantic_search(
        self, query: str, top_k: int = 20
    ) -> List[Dict[str, Any]]:
        q_vec = self.model.encode(
            [query],
            convert_to_numpy=True,
            normalize_embeddings=True,
        ).astype("float32")
        scores, indices = self.faiss_index.search(q_vec, top_k)
        scores = scores[0]
        indices = indices[0]
        results: List[Dict[str, Any]] = []
        for score, idx in zip(scores, indices):
            job_id = self.id_mapping_inv.get(int(idx))
            if job_id is None:
                continue
            results.append(
                {"job_id": job_id, "semantic_score": float(score)}
            )
        return results

    def _build_result_objects(
        self, job_ids: List[str], scores: List[float], method: SearchMethod
    ) -> List[SearchResult]:
        jobs = self.jobs_df.set_index("job_id")
        results: List[SearchResult] = []
        for job_id, score in zip(job_ids, scores):
            if job_id not in jobs.index:
                continue
            row = jobs.loc[job_id]
            snippet = row.get("full_description", "")[:300]
            matched_skills = str(row.get("required_skills", "")).split(", ")
            results.append(
                SearchResult(
                    job_id=job_id,
                    title=str(row.get("title", "")),
                    company=str(row.get("company", "")),
                    score=score,
                    method=method,
                    location=str(row.get("location", "")),
                    seniority=str(row.get("seniority", "")),
                    domain=str(row.get("domain", "")),
                    snippet=snippet,
                    matched_skills=matched_skills,
                )
            )
        return results

    def search(
        self,
        query_text: str,
        top_k: int = 10,
        method: SearchMethod = "reranked",
        filters: Optional[Dict[str, str]] = None,
    ) -> Dict[str, Any]:
        filters = filters or {}
        q_norm = normalize_text(query_text)

        start = perf_counter()

        kw_candidates = keyword_search(q_norm, top_k=max(top_k, 20))
        kw_job_ids = [c.job_id for c in kw_candidates]
        kw_scores = [c.score for c in kw_candidates]

        # Use the original query text for semantic search to preserve richer phrasing
        sem_candidates = self._semantic_search(query_text, top_k=max(top_k, 20))
        sem_lookup = {c["job_id"]: c["semantic_score"] for c in sem_candidates}

        if method == "keyword":
            job_ids, scores = kw_job_ids[:top_k], kw_scores[:top_k]
            results = self._build_result_objects(job_ids, scores, "keyword")
        elif method == "semantic":
            job_ids = [c["job_id"] for c in sem_candidates[:top_k]]
            scores = [c["semantic_score"] for c in sem_candidates[:top_k]]
            results = self._build_result_objects(job_ids, scores, "semantic")
        else:
            all_ids = list(set(kw_job_ids) | set(sem_lookup.keys()))
            candidates = []
            for jid in all_ids:
                candidates.append(
                    {
                        "job_id": jid,
                        "semantic_score": sem_lookup.get(jid, 0.0),
                        "keyword_score": dict(
                            zip(kw_job_ids, kw_scores)
                        ).get(jid, 0.0),
                    }
                )
            learned = self.learned_reranker if self.learned_reranker.model is not None else None
            reranked = rerank_candidates(q_norm, candidates, learned=learned)
            job_ids = [c["job_id"] for c in reranked[:top_k]]
            scores = [c["rerank_score"] for c in reranked[:top_k]]
            results = self._build_result_objects(job_ids, scores, "reranked")

        # Apply simple filters
        if filters:
            def _match(r: SearchResult) -> bool:
                for k, v in filters.items():
                    val = getattr(r, k, "")
                    if v and str(v).lower() not in str(val).lower():
                        return False
                return True

            results = [r for r in results if _match(r)]

        latency_ms = (perf_counter() - start) * 1000.0

        return {
            "query": query_text,
            "method": method,
            "latency_ms": latency_ms,
            "results": [r.__dict__ for r in results],
        }

