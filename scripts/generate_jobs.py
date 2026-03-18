import argparse
from pathlib import Path
from typing import List

import numpy as np
import pandas as pd

from app.core.config import get_settings
from app.core.logging_utils import setup_logging


ROLES = [
    "Data Analyst",
    "Data Scientist",
    "Machine Learning Engineer",
    "Software Engineer",
    "Backend Engineer",
    "Frontend Engineer",
    "Product Analyst",
    "Business Analyst",
    "DevOps Engineer",
    "Cybersecurity Analyst",
    "Cloud Engineer",
    "NLP Engineer",
]


DOMAINS = [
    "data",
    "software",
    "ml",
    "analytics",
    "infra",
    "security",
    "cloud",
    "nlp",
]

SENIORITY_LEVELS = ["Junior", "Mid", "Senior", "Lead"]

EMPLOYMENT_TYPES = ["Full-time", "Contract", "Part-time"]

LOCATIONS = ["San Francisco, CA", "New York, NY", "Remote", "Austin, TX", "London, UK"]


BASE_SKILLS = {
    "Data Analyst": [
        "SQL",
        "Tableau",
        "Excel",
        "Python",
        "A/B testing",
        "Power BI",
        "dashboards",
        "ETL pipelines",
    ],
    "Data Scientist": [
        "Python",
        "TensorFlow",
        "PyTorch",
        "statistics",
        "machine learning",
        "predictive modeling",
        "experimentation",
    ],
    "Machine Learning Engineer": [
        "Python",
        "ML",
        "MLOps",
        "Docker",
        "Kubernetes",
        "model serving",
        "feature engineering",
    ],
    "Software Engineer": ["Python", "Java", "Git", "APIs", "OOP", "microservices"],
    "Backend Engineer": [
        "Python",
        "Django",
        "FastAPI",
        "Databases",
        "REST",
        "gRPC",
        "scalability",
    ],
    "Frontend Engineer": [
        "React",
        "TypeScript",
        "CSS",
        "HTML",
        "UI",
        "SPA",
        "design systems",
    ],
    "Product Analyst": [
        "SQL",
        "dashboards",
        "experimentation",
        "product metrics",
        "KPI tracking",
        "A/B tests",
    ],
    "Business Analyst": [
        "stakeholder management",
        "requirements",
        "Excel",
        "process mapping",
        "reporting",
    ],
    "DevOps Engineer": [
        "CI/CD",
        "Docker",
        "Kubernetes",
        "AWS",
        "infrastructure as code",
        "monitoring",
    ],
    "Cybersecurity Analyst": [
        "threat modeling",
        "SIEM",
        "network security",
        "incident response",
        "vulnerability management",
    ],
    "Cloud Engineer": [
        "AWS",
        "Azure",
        "GCP",
        "Terraform",
        "infrastructure automation",
        "cloud networking",
    ],
    "NLP Engineer": [
        "Python",
        "NLP",
        "transformers",
        "text mining",
        "embeddings",
        "search ranking",
    ],
}


def generate_job(job_id: int, rng: np.random.Generator) -> dict:
    role = rng.choice(ROLES)
    seniority = rng.choice(SENIORITY_LEVELS, p=[0.3, 0.4, 0.2, 0.1])
    employment_type = rng.choice(EMPLOYMENT_TYPES, p=[0.8, 0.15, 0.05])
    location = rng.choice(LOCATIONS)
    domain = infer_domain(role)

    base_skills: List[str] = BASE_SKILLS[role]
    required_skills = list(
        sorted(
            set(
                rng.choice(
                    base_skills,
                    size=min(len(base_skills), rng.integers(3, len(base_skills) + 1)),
                    replace=False,
                )
            )
        )
    )
    preferred_skills = list(
        sorted(
            set(
                rng.choice(
                    base_skills,
                    size=min(len(base_skills), rng.integers(2, len(base_skills) + 1)),
                    replace=False,
                )
            )
        )
    )

    years_experience = int(
        max(
            0,
            rng.normal(
                loc={"Junior": 1, "Mid": 3, "Senior": 6, "Lead": 8}[seniority], scale=1.5
            ),
        )
    )
    education = rng.choice(
        ["BSc Computer Science", "MSc Data Science", "BSc Statistics", "PhD CS"]
    )

    title = f"{seniority} {role}"
    company = rng.choice(
        ["TechNova", "DataWorks", "CloudBridge", "InsightLabs", "SecureCore"]
    )

    # Vary responsibilities/qualifications phrasing to create richer semantics
    resp_templates = [
        (
            f"Design and deliver {role.lower()} solutions for {company}, "
            f"building end-to-end data pipelines and analytical products in the {domain} domain."
        ),
        (
            f"Own the full lifecycle of {domain} features, from discovery and design "
            f"to implementation, measurement, and iteration."
        ),
        (
            f"Partner with engineers, analysts, and product managers to translate vague business "
            f"problems into measurable, production-grade {domain} solutions."
        ),
    ]
    responsibilities = " ".join(resp_templates[: rng.integers(1, len(resp_templates) + 1)])

    qual_templates = [
        (
            f"{years_experience}+ years of experience as a {role.lower()} or similar role, "
            f"working with modern tooling such as {', '.join(required_skills[:3])}."
        ),
        (
            "Track record of shipping production systems and collaborating with cross-functional "
            "stakeholders in an agile environment."
        ),
        (
            "Comfortable balancing pragmatic delivery with long-term technical quality, "
            "including testing, observability, and documentation."
        ),
    ]
    qualifications = " ".join(
        qual_templates[: rng.integers(1, len(qual_templates) + 1)]
    )
    full_description = (
        f"{title} at {company} in {location}. "
        f"Responsibilities include {responsibilities} "
        f"Required skills: {', '.join(required_skills)}. "
        f"Preferred skills: {', '.join(preferred_skills)}. "
        f"Qualifications: {qualifications}"
    )

    return {
        "job_id": f"JOB-{job_id:05d}",
        "title": title,
        "company": company,
        "location": location,
        "seniority": seniority,
        "employment_type": employment_type,
        "domain": domain,
        "required_skills": ", ".join(required_skills),
        "preferred_skills": ", ".join(preferred_skills),
        "years_experience": years_experience,
        "education": education,
        "responsibilities": responsibilities,
        "qualifications": qualifications,
        "full_description": full_description,
    }


def infer_domain(role: str) -> str:
    if "Cybersecurity" in role:
        return "security"
    if "Data" in role or "Analyst" in role:
        return "analytics"
    if "Machine Learning" in role or "NLP" in role:
        return "ml"
    if "DevOps" in role or "Cloud" in role:
        return "infra"
    if "Frontend" in role:
        return "frontend"
    if "Backend" in role or "Software" in role:
        return "software"
    return "general"


def main(num_jobs: int = 8000, seed: int = 42) -> None:
    settings = get_settings()
    logger = setup_logging("generate_jobs")
    rng = np.random.default_rng(seed)

    jobs: List[dict] = [generate_job(i + 1, rng) for i in range(num_jobs)]
    df = pd.DataFrame(jobs)

    settings.raw_data_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(settings.raw_data_path, index=False)
    logger.info(
        "Generated %d synthetic jobs at %s", num_jobs, settings.raw_data_path.as_posix()
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate synthetic job postings.")
    parser.add_argument("--num_jobs", type=int, default=8000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    main(num_jobs=args.num_jobs, seed=args.seed)

