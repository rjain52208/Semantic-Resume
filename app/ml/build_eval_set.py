from __future__ import annotations

from typing import List, Dict, Tuple

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.utils.text_utils import normalize_text


def _role_family(title: str) -> str:
    base = title.replace("Junior", "").replace("Mid", "").replace("Senior", "").replace(
        "Lead", ""
    )
    return base.strip()


SYNONYMS = {
    "docker": ["containerization", "containers"],
    "kubernetes": ["orchestration", "k8s"],
    "sql": ["relational queries", "analytics queries"],
    "tableau": ["bi dashboards", "reporting"],
    "power": ["bi dashboards", "reporting"],  # catches "power bi" tokenization
    "fastapi": ["api service", "backend api"],
    "terraform": ["infrastructure as code", "iac"],
    "siem": ["security monitoring", "alert triage"],
    "network": ["networking", "traffic analysis"],
    "transformers": ["llm models", "deep learning nlp"],
    "embeddings": ["vector representations", "semantic vectors"],
}


def _skill_tokens(skills_str: str) -> List[str]:
    return [t for t in normalize_text(skills_str).split() if t]


def _pick_relevant_jobs_for_skills(
    jobs_df: pd.DataFrame,
    domain: str,
    canonical_skill_tokens: List[str],
    rng: np.random.Generator,
    k_rels: int,
) -> List[str]:
    """
    Pick 2-3 relevant jobs by structured match:
    same domain and containing at least 2 of the canonical skill tokens.
    This aligns labels to query intent without using retrieval outputs (no leakage).
    """
    canon = set(canonical_skill_tokens)
    scored: List[Tuple[str, float, str]] = []
    domain_df = jobs_df[jobs_df["domain"] == domain].copy()
    for _, r in domain_df.iterrows():
        jid = str(r["job_id"])
        role_family = str(r.get("role_family", ""))
        sk = set(_skill_tokens(str(r.get("required_skills", "")) + " " + str(r.get("preferred_skills", ""))))
        overlap = len(canon & sk)
        if overlap >= min(2, len(canon)):
            scored.append((jid, float(overlap), role_family))

    if not scored:
        # fallback: take any job from the domain
        fallback = domain_df.sample(k_rels, random_state=int(rng.integers(0, 1e9)))["job_id"].astype(str).tolist()
        return fallback

    # Prefer higher overlap, but also diversify role_family when possible
    scored.sort(key=lambda x: x[1], reverse=True)
    chosen: List[str] = []
    seen_families: set[str] = set()
    for jid, _, fam in scored:
        if fam and fam not in seen_families:
            chosen.append(jid)
            seen_families.add(fam)
        if len(chosen) >= k_rels:
            break
    if len(chosen) < k_rels:
        remaining = [jid for jid, _, _ in scored if jid not in chosen]
        rng.shuffle(remaining)
        chosen.extend(remaining[: (k_rels - len(chosen))])
    return chosen[:k_rels]


def _paraphrase_skills(skills: List[str], rng: np.random.Generator) -> str:
    # Use 2-3 items, and swap some for synonyms to reduce lexical overlap
    base = skills[:]
    rng.shuffle(base)
    picked = base[:3]
    out: List[str] = []
    for s in picked:
        tok = normalize_text(s)
        if tok in SYNONYMS and rng.random() < 0.6:
            out.append(rng.choice(SYNONYMS[tok]))
        else:
            # occasionally generalize
            if tok in ["sql", "python"] and rng.random() < 0.5:
                out.append("data analysis")
            else:
                out.append(s)
    return ", ".join(out[: rng.integers(2, 4)])


def generate_eval_queries(num_queries: int = 200, seed: int = 123) -> pd.DataFrame:
    """
    Build a realistic evaluation set for job matching:
    - paraphrastic resume/project/intent queries (less title copying)
    - 2-3 relevant job_ids per query (plausible alternatives, not huge sets)
    """
    settings = get_settings()
    logger = setup_logging("build_eval_set")
    rng = np.random.default_rng(seed)

    jobs_df = pd.read_csv(settings.processed_jobs_path)
    jobs_df["role_family"] = jobs_df["title"].apply(_role_family)

    rows: List[Dict] = []

    templates = {
        "candidate_summary": [
            "Built end-to-end systems for {domain_phrase}, partnering with product and engineering; used {skills} to deliver measurable impact.",
            "Led projects translating messy business questions into production solutions; applied {skills} across the workflow.",
            "Worked cross-functionally to ship {domain_phrase} capabilities; focused on reliability, monitoring, and stakeholder communication.",
        ],
        "project_based": [
            "Shipped a project involving {domain_phrase}: data ingestion, modeling/logic, and a lightweight API; tools included {skills}.",
            "Implemented pipelines and reporting for {domain_phrase}, improving latency and data quality; used {skills}.",
            "Owned an initiative around {domain_phrase}, focusing on scalable design and automation with {skills}.",
        ],
        "intent": [
            "Looking for roles where I can work on {domain_phrase} and apply {skills} to real product problems.",
            "Seeking positions focused on {domain_phrase}, especially work that involves experimentation and stakeholder-facing deliverables.",
            "Interested in teams building {domain_phrase} systems with strong engineering fundamentals; experience with {skills}.",
        ],
        "semantic_heavy": [
            "Worked on semantic retrieval and ranking: embeddings, nearest-neighbor search, and search APIs; comfortable with {skills}.",
            "Experience improving decision-making through {domain_phrase}, metrics design, and experimentation; tools: {skills}.",
            "Built automation and reliability improvements for {domain_phrase} workflows; leveraged {skills} for reproducibility.",
        ],
    }

    # Build a domain->skills pool from the dataset itself
    domain_skill_pool: Dict[str, List[str]] = {}
    for d, sub in jobs_df.groupby("domain"):
        all_sk = []
        for s in sub["required_skills"].astype(str).tolist():
            all_sk.extend([x.strip() for x in s.split(",") if x.strip()])
        # de-dup while preserving order
        seen = set()
        uniq = []
        for x in all_sk:
            nx = normalize_text(x)
            if nx and nx not in seen:
                seen.add(nx)
                uniq.append(x)
        domain_skill_pool[str(d)] = uniq

    domains = list(domain_skill_pool.keys())

    for qid in range(1, num_queries + 1):
        # Choose a domain + a small canonical skill set, then paraphrase into a resume-like query
        domain = str(rng.choice(domains))
        pool = domain_skill_pool.get(domain, [])
        if len(pool) < 5:
            anchor = jobs_df.sample(1, random_state=int(rng.integers(0, 1e9))).iloc[0]
            pool = str(anchor["required_skills"]).split(", ")

        rng.shuffle(pool)
        canonical = pool[:3]
        canonical_tokens = [normalize_text(s) for s in canonical if s]
        skills_phrase = _paraphrase_skills(canonical, rng)
        domain_phrase = {
            "analytics": "analytics and experimentation",
            "ml": "machine learning and modeling",
            "infra": "cloud infrastructure and automation",
            "security": "security monitoring and incident response",
            "frontend": "user interfaces and web applications",
            "software": "backend services and APIs",
            "nlp": "NLP, search, and ranking",
        }.get(domain, f"{domain} work")

        q_type = rng.choice(
            ["candidate_summary", "project_based", "intent", "semantic_heavy"],
            p=[0.35, 0.25, 0.25, 0.15],
        )
        tmpl = rng.choice(templates[q_type])

        query_text = tmpl.format(
            domain_phrase=domain_phrase,
            skills=skills_phrase,
            role_family="",
        )

        # 2-3 relevant jobs per query (realistic alternatives)
        k_rels = int(rng.choice([2, 3], p=[0.6, 0.4]))
        relevant_sample = _pick_relevant_jobs_for_skills(
            jobs_df=jobs_df,
            domain=domain,
            canonical_skill_tokens=canonical_tokens,
            rng=rng,
            k_rels=k_rels,
        )

        rows.append(
            {
                "query_id": f"Q{qid:04d}",
                "query_text": query_text,
                "relevant_job_ids": ";".join(relevant_sample),
                "domain": domain,
                "role_family": "",  # intentionally omitted in many queries
                "query_type": q_type,
            }
        )

    df = pd.DataFrame(rows)
    settings.eval_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(settings.eval_queries_path, index=False)
    logger.info(
        "Generated %d evaluation queries at %s",
        num_queries,
        settings.eval_queries_path.as_posix(),
    )
    return df


if __name__ == "__main__":
    generate_eval_queries()

