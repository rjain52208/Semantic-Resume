from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import mlflow
from mlflow.exceptions import MlflowException

from app.core.config import get_settings


def init_mlflow() -> None:
    settings = get_settings()
    # Fallback to local ./mlruns if remote tracking URI is not reachable
    try:
        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)
    except MlflowException:
        local_uri = str((settings.output_dir / "mlruns").resolve())
        mlflow.set_tracking_uri(local_uri)
        mlflow.set_experiment(settings.mlflow_experiment_name)


def log_run(
    params: Dict,
    metrics: Dict[str, float],
    artifacts: List[Path],
    run_name: str = "semantic_resume_experiment",
) -> str:
    init_mlflow()
    with mlflow.start_run(run_name=run_name) as run:
        for k, v in params.items():
            mlflow.log_param(k, v)
        for k, v in metrics.items():
            mlflow.log_metric(k, v)
        for path in artifacts:
            if path.exists():
                mlflow.log_artifact(str(path), artifact_path="artifacts")
        return run.info.run_id

