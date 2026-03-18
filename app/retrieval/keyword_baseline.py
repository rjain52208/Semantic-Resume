from __future__ import annotations

from dataclasses import dataclass
from typing import List, Tuple

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel

from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.utils.io_utils import save_joblib, load_joblib, load_dataframe
from app.utils.text_utils import normalize_text


VECTORIZER_PATH = "keyword_vectorizer.joblib"
TFIDF_MATRIX_PATH = "keyword_tfidf.joblib"


@dataclass
class KeywordResult:
    job_id: str
    score: float


def build_keyword_index() -> None:
    settings = get_settings()
    logger = setup_logging("keyword_baseline")

    corpus_df: pd.DataFrame = load_dataframe(settings.corpus_path)
    texts = corpus_df["text"].tolist()

    vectorizer = TfidfVectorizer(max_features=50000)
    tfidf_matrix = vectorizer.fit_transform(texts)

    save_joblib(settings.artifact_dir / VECTORIZER_PATH, vectorizer)
    save_joblib(settings.artifact_dir / TFIDF_MATRIX_PATH, tfidf_matrix)

    logger.info(
        "Built keyword TF-IDF index for %d documents", tfidf_matrix.shape[0]
    )


def load_keyword_index() -> Tuple[TfidfVectorizer, np.ndarray, List[str]]:
    settings = get_settings()
    vectorizer = load_joblib(settings.artifact_dir / VECTORIZER_PATH)
    tfidf_matrix = load_joblib(settings.artifact_dir / TFIDF_MATRIX_PATH)
    corpus_df: pd.DataFrame = load_dataframe(settings.corpus_path)
    job_ids = corpus_df["job_id"].astype(str).tolist()
    return vectorizer, tfidf_matrix, job_ids


def keyword_search(
    query: str, top_k: int = 10
) -> List[KeywordResult]:
    vectorizer, tfidf_matrix, job_ids = load_keyword_index()
    norm_query = normalize_text(query)
    q_vec = vectorizer.transform([norm_query])
    scores = linear_kernel(q_vec, tfidf_matrix).ravel()
    top_idx = np.argsort(-scores)[:top_k]
    results = [
        KeywordResult(job_id=job_ids[i], score=float(scores[i]))
        for i in top_idx
    ]
    return results

