from __future__ import annotations

from pathlib import Path

from training.models import ModelTrainingResult


def log_training_result(
    result: ModelTrainingResult, artifact_path: str | Path | None = None
) -> None:
    try:
        import mlflow  # type: ignore
    except Exception:
        return

    with mlflow.start_run(run_name=f"wealth_retention_{result.model_name}"):
        mlflow.log_params({"model_name": result.model_name, "target_column": result.target_column})
        mlflow.log_metrics(result.metrics)
        if artifact_path is not None:
            mlflow.log_artifact(str(artifact_path))
