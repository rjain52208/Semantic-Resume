from pathlib import Path

import pandas as pd

from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.utils.io_utils import save_dataframe
from app.utils.text_utils import join_fields, normalize_text


TEXT_FIELDS = [
    "title",
    "company",
    "location",
    "seniority",
    "employment_type",
    "domain",
    "required_skills",
    "preferred_skills",
    "responsibilities",
    "qualifications",
    "full_description",
]


def build_corpus(jobs_df: pd.DataFrame) -> pd.DataFrame:
    texts = []
    for _, row in jobs_df.iterrows():
        combined = join_fields([row.get(f, "") for f in TEXT_FIELDS])
        normalized = normalize_text(combined)
        texts.append(normalized)
    corpus_df = pd.DataFrame(
        {"job_id": jobs_df["job_id"].astype(str).tolist(), "text": texts}
    )
    return corpus_df


def preprocess_jobs(raw_path: Path | None = None) -> None:
    settings = get_settings()
    logger = setup_logging("preprocess_jobs")

    raw_path = raw_path or settings.raw_data_path
    logger.info("Loading raw jobs from %s", raw_path.as_posix())
    jobs_df = pd.read_csv(raw_path)

    jobs_df = jobs_df.dropna(subset=["job_id", "title", "full_description"])
    jobs_df["job_id"] = jobs_df["job_id"].astype(str)

    corpus_df = build_corpus(jobs_df)

    save_dataframe(settings.processed_jobs_path, jobs_df)
    save_dataframe(settings.corpus_path, corpus_df)

    logger.info(
        "Saved processed jobs to %s and corpus to %s",
        settings.processed_jobs_path.as_posix(),
        settings.corpus_path.as_posix(),
    )


if __name__ == "__main__":
    preprocess_jobs()

