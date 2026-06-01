from __future__ import annotations

import pytest

pytest.importorskip("sklearn")

from etl.sources import LocalFinancialDataSource
from features.retention_features import build_feature_frame
from training.models import train_candidate_models


def test_train_candidate_models_returns_metrics() -> None:
    data = LocalFinancialDataSource("data/sample").load_all()
    frame = build_feature_frame(data)

    result = train_candidate_models(frame, use_optional_boosters=False)

    assert result.model_name in {"logistic_regression", "random_forest"}
    assert "roc_auc" in result.metrics
    assert 0.0 <= result.metrics["accuracy"] <= 1.0
    assert "total_aum" in result.feature_columns
