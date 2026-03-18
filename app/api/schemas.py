from __future__ import annotations

from typing import List, Optional, Literal, Dict, Any

from pydantic import BaseModel, Field


SearchMethod = Literal["keyword", "semantic", "reranked"]


class SearchFilters(BaseModel):
    location: Optional[str] = None
    seniority: Optional[str] = None
    domain: Optional[str] = None
    employment_type: Optional[str] = Field(None, alias="employment_type")


class SearchRequest(BaseModel):
    query_text: str
    top_k: int = 10
    method: SearchMethod = "reranked"
    filters: Optional[SearchFilters] = None


class SearchResultItem(BaseModel):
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


class SearchResponse(BaseModel):
    query: str
    method: SearchMethod
    latency_ms: float
    results: List[SearchResultItem]


class MetricsSummary(BaseModel):
    evaluation: Dict[str, Any]
    latency: Dict[str, Any]

