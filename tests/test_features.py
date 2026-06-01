from __future__ import annotations

from etl.sources import LocalFinancialDataSource
from features.retention_features import build_feature_frame


def test_feature_builder_creates_retention_signals() -> None:
    data = LocalFinancialDataSource("data/sample").load_all()

    features = build_feature_frame(data)

    assert len(features) == 16
    assert "retention" not in features.columns
    assert "advisor_engagement_score" in features.columns
    assert "consolidation_opportunity_score" in features.columns
    assert features["consolidation_opportunity_score"].between(0, 1).all()
    assert features["relationship_health_score"].between(0, 1).all()

