from __future__ import annotations

from dataclasses import dataclass
from typing import List, Dict, Sequence, Optional, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from app.core.config import get_settings
from app.utils.io_utils import save_joblib, load_joblib
from app.utils.text_utils import normalize_text


RERANKER_VERSION = "v3_lr_trained"
RERANKER_MODEL_PATH = "reranker_lr.joblib"


DOMAIN_INTENT_KEYWORDS = {
    "analytics": {
        "sql",
        "power",
        "bi",
        "tableau",
        "dashboard",
        "dashboards",
        "etl",
        "pipeline",
        "pipelines",
        "kpi",
        "reporting",
        "excel",
        "experimentation",
        "ab",
        "testing",
    },
    "infra": {
        "docker",
        "containers",
        "containerization",
        "kubernetes",
        "k8s",
        "terraform",
        "iac",
        "ci",
        "cd",
        "cicd",
        "monitoring",
        "deployment",
        "orchestration",
        "aws",
        "gcp",
        "azure",
    },
    "frontend": {"react", "typescript", "css", "html", "ui", "spa"},
    "security": {
        "siem",
        "incident",
        "response",
        "vulnerability",
        "threat",
        "monitoring",
        "alert",
        "triage",
    },
    "ml": {
        "pytorch",
        "tensorflow",
        "model",
        "models",
        "mlops",
        "serving",
        "feature",
        "training",
        "inference",
    },
    "nlp": {"nlp", "embeddings", "retrieval", "ranking", "search", "transformers"},
    "software": {"api", "apis", "microservices", "backend", "grpc", "rest"},
}

NLP_SEARCH_INTENT_KEYWORDS = {
    "nlp",
    "embeddings",
    "embedding",
    "nearest",
    "neighbor",
    "neighbors",
    "retrieval",
    "relevance",
    "ranking",
    "search",
    "vector",
    "vectors",
    "api",
    "apis",
    "information",
    "retriever",
    "model",
    "serving",
}

SECURITY_INTENT_KEYWORDS = {
    "incident",
    "response",
    "alert",
    "triage",
    "soc",
    "siem",
    "threat",
    "hunting",
    "monitoring",
    "false",
    "positives",
    "positive",
    "detection",
    "engineering",
    "security",
    "vulnerability",
    "management",
    "cyber",
    "defense",
}


def infer_query_domain(query_text: str) -> tuple[Optional[str], float]:
    """
    Lightweight intent inference for reranking:
    returns (domain, confidence) based on keyword hits.
    """
    q = normalize_text(query_text)
    tokens = set(q.split())
    scores = {}
    for domain, kws in DOMAIN_INTENT_KEYWORDS.items():
        scores[domain] = len(tokens & kws)
    best = max(scores.items(), key=lambda x: x[1])
    # require at least 2 hits to be considered confident
    if best[1] >= 2:
        total = sum(scores.values()) or 1
        conf = best[1] / total
        inferred = best[0]
        # The synthetic dataset uses `domain="ml"` for NLP/search-related roles.
        # Map inferred `nlp` intent to `ml` so domain alignment works.
        if inferred == "nlp":
            inferred = "ml"
        return inferred, float(conf)
    return None, 0.0


def _phrase_skill_matches(query_norm: str, skills_csv: str) -> int:
    """
    Count phrase-level skill matches like 'power bi' or 'a b testing'.
    """
    count = 0
    for raw in str(skills_csv).split(","):
        phrase = normalize_text(raw)
        if not phrase:
            continue
        # require all tokens present (order-insensitive)
        toks = phrase.split()
        if toks and all(t in query_norm.split() for t in toks):
            count += 1
    return count


def _intent_strength(query_norm: str, keywords: set[str]) -> float:
    tokens = set(query_norm.split())
    hit = len(tokens & keywords)
    # Normalize by query token count to keep [0..1]-ish ranges
    denom = max(1, len(tokens))
    return hit / denom


@dataclass
class RerankFeatures:
    semantic_score: float
    keyword_score: float
    title_similarity: float
    skill_overlap: int
    skill_overlap_ratio: float
    seniority_match: float
    location_match: float
    domain_match: float
    experience_alignment: float


def features_to_vector(f: RerankFeatures) -> np.ndarray:
    return np.array(
        [
            f.semantic_score,
            f.keyword_score,
            f.title_similarity,
            float(f.skill_overlap),
            f.skill_overlap_ratio,
            f.seniority_match,
            f.location_match,
            f.domain_match,
            f.experience_alignment,
        ],
        dtype=np.float32,
    )


FEATURE_NAMES = [
    "semantic_score",
    "keyword_score",
    "title_similarity",
    "skill_overlap",
    "skill_overlap_ratio",
    "seniority_match",
    "location_match",
    "domain_match",
    "experience_alignment",
]


def compute_features_for_candidate(
    query_text: str,
    job_row: pd.Series,
    semantic_score: float,
    keyword_score: float,
) -> RerankFeatures:
    q_norm = normalize_text(query_text)
    query_domain, query_domain_conf = infer_query_domain(query_text)
    nlp_intent = _intent_strength(q_norm, NLP_SEARCH_INTENT_KEYWORDS)
    sec_intent = _intent_strength(q_norm, SECURITY_INTENT_KEYWORDS)
    title = str(job_row.get("title", ""))
    required_skills = str(job_row.get("required_skills", ""))
    preferred_skills = str(job_row.get("preferred_skills", ""))
    seniority = str(job_row.get("seniority", ""))
    location = str(job_row.get("location", ""))
    domain = str(job_row.get("domain", ""))

    title_norm = normalize_text(title)
    q_tokens = set(q_norm.split())
    title_tokens = set(title_norm.split())
    if title_tokens:
        title_similarity = len(q_tokens & title_tokens) / len(title_tokens)
    else:
        title_similarity = 0.0

    # Intent-aware title boost: resume queries rarely include exact titles.
    # If we infer "analytics", prefer analyst-oriented titles.
    if query_domain == "analytics":
        analytics_bi_tokens = {"etl", "dashboard", "dashboards", "power", "bi", "reporting", "kpi", "sql"}
        bi_intent = len(q_tokens & analytics_bi_tokens) >= 2

        if "analyst" in title_norm:
            title_similarity = min(1.0, title_similarity + 0.25)

        # Stronger boost for clearly BI / data analyst flavors when BI intent detected.
        if bi_intent:
            if any(kw in title_norm for kw in ["data analyst", "product analyst", "analytics engineer", "bi analyst"]):
                title_similarity = min(1.0, title_similarity + 0.25)
            # Slightly de-emphasize very generic business analyst when BI intent is clear.
            if "business analyst" in title_norm and not any(
                kw in title_norm for kw in ["data analyst", "product analyst", "analytics engineer", "bi analyst"]
            ):
                title_similarity = max(0.0, title_similarity - 0.1)

    # NLP/search intent: boost ML and search-backend roles
    if (query_domain == "ml" and nlp_intent >= 0.08) or (nlp_intent >= 0.12):
        # Titles in this dataset tend to be role-family names, not "Search Engineer".
        if any(kw in title_norm for kw in ["machine learning engineer", "data scientist", "nlp engineer"]):
            title_similarity = min(1.0, title_similarity + 0.25)
        elif any(kw in title_norm for kw in ["backend engineer", "software engineer"]):
            title_similarity = min(1.0, title_similarity + 0.15)

    # Security/monitoring intent: boost SOC/incident/tier-1 style titles
    if (sec_intent >= 0.08):
        if "security" in title_norm or "cybersecurity" in title_norm or "analyst" in title_norm:
            title_similarity = min(1.0, title_similarity + 0.2)

    skills_tokens = set(
        normalize_text(required_skills + " " + preferred_skills).split()
    )
    token_overlap = len(q_tokens & skills_tokens)
    phrase_overlap = _phrase_skill_matches(q_norm, required_skills) + _phrase_skill_matches(
        q_norm, preferred_skills
    )
    # phrase overlaps carry slightly more weight than individual token overlaps
    skill_overlap = int(token_overlap + 2 * phrase_overlap)
    skill_overlap_ratio = (
        skill_overlap / len(skills_tokens) if skills_tokens else 0.0
    )

    seniority_match = 1.0 if seniority.lower() in q_norm else 0.0
    location_match = 1.0 if location.lower().split(",")[0].lower() in q_norm else 0.0
    # Domain match should reflect query intent (queries rarely spell domain labels).
    if sec_intent >= 0.08:
        domain_match = 1.0 if domain.lower() == "security" else 0.0
    elif (query_domain == "ml" and nlp_intent >= 0.08) or (nlp_intent >= 0.12):
        # Prefer ML and search-relevant backend roles for NLP/search queries.
        domain_match = 1.0 if domain.lower() in {"ml", "software"} else 0.0
    elif query_domain and query_domain_conf >= 0.35:
        domain_match = 1.0 if domain.lower() == query_domain else 0.0
    else:
        domain_match = 1.0 if domain.lower() in q_norm else 0.0

    years_experience = float(job_row.get("years_experience", 0) or 0)
    # crude heuristic: resume-style queries often mention "senior" etc.; keep simple
    if "senior" in q_norm and years_experience >= 5:
        experience_alignment = 1.0
    elif "junior" in q_norm and years_experience <= 2:
        experience_alignment = 1.0
    else:
        experience_alignment = 0.5

    return RerankFeatures(
        semantic_score=semantic_score,
        keyword_score=keyword_score,
        title_similarity=title_similarity,
        skill_overlap=skill_overlap,
        skill_overlap_ratio=skill_overlap_ratio,
        seniority_match=seniority_match,
        location_match=location_match,
        domain_match=domain_match,
        experience_alignment=experience_alignment,
    )


def combine_features(feat: RerankFeatures) -> float:
    # fallback heuristic (used if no trained model available)
    return float(
        0.7 * feat.semantic_score
        + 0.15 * feat.keyword_score
        + 0.08 * feat.title_similarity
        + 0.03 * feat.skill_overlap_ratio
        + 0.02 * feat.skill_overlap
        + 0.03 * feat.seniority_match
        + 0.02 * feat.location_match
        + 0.02 * feat.domain_match
        + 0.02 * feat.experience_alignment
    )


class LearnedReranker:
    """
    Lightweight learning-to-rank:
    - Train logistic regression on candidate features (relevant vs not relevant)
    - Use predicted probability as rerank score
    """

    def __init__(self) -> None:
        self.settings = get_settings()
        self.model: Optional[LogisticRegression] = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        clf = LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            solver="liblinear",
        )
        clf.fit(X, y)
        self.model = clf
        save_joblib(self.settings.artifact_dir / RERANKER_MODEL_PATH, clf)

    def load_if_available(self) -> bool:
        path = self.settings.artifact_dir / RERANKER_MODEL_PATH
        if not path.exists():
            return False
        self.model = load_joblib(path)
        return True

    def score(self, X: np.ndarray) -> np.ndarray:
        if self.model is None:
            raise ValueError("Reranker model not loaded.")
        # probability of class 1
        return self.model.predict_proba(X)[:, 1]


def rerank_candidates(
    query_text: str,
    candidates: Sequence[Dict],
    learned: Optional[LearnedReranker] = None,
) -> List[Dict]:
    settings = get_settings()
    jobs_df = pd.read_csv(settings.processed_jobs_path)
    job_lookup = jobs_df.set_index("job_id")

    learned_available = learned is not None and learned.model is not None
    q_norm = normalize_text(query_text)
    nlp_intent = _intent_strength(q_norm, NLP_SEARCH_INTENT_KEYWORDS)
    sec_intent = _intent_strength(q_norm, SECURITY_INTENT_KEYWORDS)
    query_domain, query_domain_conf = infer_query_domain(query_text)
    query_domain, query_domain_conf = infer_query_domain(query_text)

    enriched = []
    feature_rows: List[np.ndarray] = []
    for c in candidates:
        job_id = c["job_id"]
        semantic_score = c.get("semantic_score", 0.0)
        keyword_score = c.get("keyword_score", 0.0)
        if job_id not in job_lookup.index:
            continue
        job_row = job_lookup.loc[job_id]
        feats = compute_features_for_candidate(
            query_text=query_text,
            job_row=job_row,
            semantic_score=semantic_score,
            keyword_score=keyword_score,
        )
        c = dict(c)
        if learned_available:
            feature_rows.append(features_to_vector(feats))
            # score later in a batch
            c["rerank_score"] = 0.0
        else:
            c["rerank_score"] = combine_features(feats)
        enriched.append(c)

    if learned_available and enriched:
        X = np.vstack(feature_rows) if feature_rows else np.zeros((0, len(FEATURE_NAMES)), dtype=np.float32)
        scores = learned.score(X)
        for i, s in enumerate(scores):
            enriched[i]["rerank_score"] = float(s)

    # Post-adjustment: penalize mismatches for strong intent queries.
    # This is lightweight and does not require retraining.
    for c in enriched:
        jid = c["job_id"]
        if jid not in job_lookup.index:
            continue
        cand_domain = str(job_lookup.loc[jid].get("domain", "")).lower()
        if sec_intent >= 0.08:
            # Demo-oriented: for strong security intent, avoid keyword-only bleed-through
            # from analytics roles by strongly favoring `domain="security"` candidates.
            if cand_domain == "security":
                c["rerank_score"] = float(c["rerank_score"]) * 1.75
            else:
                c["rerank_score"] = float(c["rerank_score"]) * 0.12
        elif (query_domain == "ml" and nlp_intent >= 0.08) or (nlp_intent >= 0.12):
            if cand_domain in {"ml", "software"}:
                c["rerank_score"] = float(c["rerank_score"]) * 1.10
            else:
                c["rerank_score"] = float(c["rerank_score"]) * 0.35
        elif query_domain and query_domain_conf >= 0.35:
            if cand_domain and cand_domain != query_domain:
                c["rerank_score"] = float(c["rerank_score"]) * 0.40
            elif cand_domain == query_domain:
                c["rerank_score"] = float(c["rerank_score"]) * 1.15

    enriched.sort(key=lambda x: x["rerank_score"], reverse=True)
    return enriched

