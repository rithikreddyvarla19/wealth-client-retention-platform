from __future__ import annotations

from api.scoring import RetentionScoringService, risk_tier


def test_heuristic_scoring_returns_advisor_actions() -> None:
    service = RetentionScoringService(model_artifact_path="outputs/nonexistent.joblib")

    result = service.score(
        "C1",
        {
            "withdrawal_to_aum_ratio": 0.09,
            "aum_90d_change_pct": -0.08,
            "advisor_engagement_score": 0.2,
            "digital_engagement_score": 0.1,
            "avg_sentiment_score": 0.3,
            "external_asset_ratio": 0.7,
            "household_income": 900000,
        },
    )

    assert result["client_id"] == "C1"
    assert result["retention_risk_score"] > 0.5
    assert result["recommended_actions"]
    assert result["consolidation_opportunity_score"] > 0.45


def test_risk_tier_boundaries() -> None:
    assert risk_tier(0.10) == "low"
    assert risk_tier(0.35) == "medium"
    assert risk_tier(0.60) == "high"
    assert risk_tier(0.80) == "critical"

