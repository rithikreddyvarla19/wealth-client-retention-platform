from __future__ import annotations

from pathlib import Path

import pandas as pd

from etl.sources import LocalFinancialDataSource
from features.retention_features import build_feature_frame
from training.mlflow_tracking import log_training_result
from training.models import ModelTrainingResult, train_candidate_models


def train_from_local_data(
    data_dir: str | Path,
    output_dir: str | Path,
    use_optional_boosters: bool = True,
) -> ModelTrainingResult:
    data = LocalFinancialDataSource(data_dir).load_all()
    features = build_feature_frame(data)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    features.to_csv(output / "retention_features.csv", index=False)
    result = train_candidate_models(features, use_optional_boosters=use_optional_boosters)
    model_path = result.save(output)
    log_training_result(result, artifact_path=model_path)
    return result


def load_training_frame(path: str | Path) -> pd.DataFrame:
    return pd.read_csv(path)

