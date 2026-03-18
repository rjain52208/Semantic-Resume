from __future__ import annotations

import faiss
import numpy as np
import pandas as pd
from pathlib import Path
from typing import Tuple, List

from app.core.config import get_settings
from app.core.logging_utils import setup_logging
from app.utils.io_utils import save_json, load_json, load_dataframe
from .embed import build_job_embeddings, load_job_embeddings


def build_faiss_index() -> Tuple[faiss.Index, List[str]]:
    settings = get_settings()
    logger = setup_logging("faiss_index")

    if settings.job_embeddings_path.exists():
        embeddings = load_job_embeddings()
        logger.info(
            "Loaded existing embeddings from %s",
            settings.job_embeddings_path.as_posix(),
        )
    else:
        artifacts = build_job_embeddings()
        embeddings = artifacts.embeddings

    corpus_df: pd.DataFrame = load_dataframe(settings.corpus_path)
    job_ids: List[str] = corpus_df["job_id"].astype(str).tolist()

    dim = embeddings.shape[1]
    index = faiss.IndexFlatIP(dim)
    index.add(embeddings.astype("float32"))

    faiss.write_index(index, str(settings.faiss_index_path))

    id_mapping = {int(i): job_id for i, job_id in enumerate(job_ids)}
    save_json(settings.id_mapping_path, id_mapping)

    logger.info(
        "Built FAISS index with %d vectors (dim=%d) at %s",
        len(job_ids),
        dim,
        settings.faiss_index_path.as_posix(),
    )

    # Update index summary with index metadata
    index_summary_path = settings.output_dir / "metrics" / "index_summary.json"
    if index_summary_path.exists():
        summary = load_json(index_summary_path)
    else:
        summary = {}
    summary.update(
        {
            "faiss_index_path": settings.faiss_index_path.as_posix(),
            "id_mapping_path": settings.id_mapping_path.as_posix(),
            "index_type": "IndexFlatIP",
            "num_vectors": len(job_ids),
        }
    )
    save_json(index_summary_path, summary)

    return index, job_ids


def load_faiss_index() -> Tuple[faiss.Index, dict]:
    settings = get_settings()
    index = faiss.read_index(str(settings.faiss_index_path))
    id_mapping = load_json(settings.id_mapping_path)
    return index, id_mapping

