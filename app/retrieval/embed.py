from __future__ import annotations

from dataclasses import dataclass
from time import perf_counter
from typing import Optional

import numpy as np
import pandas as pd
from sentence_transformers import SentenceTransformer

from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.utils.io_utils import save_numpy, save_json, load_dataframe


@dataclass
class EmbeddingArtifacts:
    embeddings: np.ndarray
    dim: int
    corpus_size: int
    model_name: str
    build_time_sec: float


def load_model(model_name: Optional[str] = None) -> SentenceTransformer:
    settings = get_settings()
    model_name = model_name or settings.embedding_model_name
    return SentenceTransformer(model_name)


def build_job_embeddings() -> EmbeddingArtifacts:
    settings = get_settings()
    logger = setup_logging("embed_jobs")

    corpus_df: pd.DataFrame = load_dataframe(settings.corpus_path)
    texts = corpus_df["text"].tolist()
    corpus_size = len(texts)

    model = load_model()
    logger.info("Loaded embedding model %s", model.__class__.__name__)

    start = perf_counter()
    embeddings = model.encode(
        texts,
        batch_size=64,
        show_progress_bar=True,
        convert_to_numpy=True,
        normalize_embeddings=True,
    )
    build_time = perf_counter() - start

    dim = embeddings.shape[1]
    logger.info(
        "Built embeddings for %d jobs, dim=%d in %.2fs",
        corpus_size,
        dim,
        build_time,
    )

    save_numpy(settings.job_embeddings_path, embeddings)

    index_summary_path = settings.output_dir / "metrics" / "index_summary.json"
    save_json(
        index_summary_path,
        {
            "corpus_size": corpus_size,
            "embedding_dim": dim,
            "embedding_model": settings.embedding_model_name,
            "embedding_build_time_sec": build_time,
        },
    )

    return EmbeddingArtifacts(
        embeddings=embeddings,
        dim=dim,
        corpus_size=corpus_size,
        model_name=settings.embedding_model_name,
        build_time_sec=build_time,
    )


def load_job_embeddings() -> np.ndarray:
    settings = get_settings()
    from app.utils.io_utils import load_numpy

    return load_numpy(settings.job_embeddings_path)

