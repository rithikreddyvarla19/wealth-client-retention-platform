from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import pandas as pd

from explainability.shap_explainer import explain_client


class RetentionScoringService:
    def __init__(self, model_artifact_path: str | Path | None = None) -> None:
        self.model_artifact_path = Path(
            model_artifact_path or os.getenv("MODEL_ARTIFACT_PATH", "outputs/best_model.joblib")
        )
        self._artifact: dict[str, Any] | None = None

    @property
    def artifact(self) -> dict[str, Any] | None:
        if self._artifact is None and self.model_artifact_path.exists():
            self._artifact = load_artifact(self.model_artifact_path)
        return self._artifact

    def score(self, client_id: str, features: dict[str, Any]) -> dict[str, Any]:
        risk_score = self._predict_probability(features)
        opportunity_score = float(
            features.get("consolidation_opportunity_score", self._heuristic_opportunity(features))
        )
        top_drivers = self._top_drivers(features)
        return {
            "client_id": client_id,
            "retention_risk_score": round(risk_score, 6),
            "risk_tier": risk_tier(risk_score),
            "consolidation_opportunity_score": round(max(0.0, min(1.0, opportunity_score)), 6),
            "top_drivers": top_drivers,
            "recommended_actions": recommended_actions(risk_score, opportunity_score, top_drivers),
        }

    def _predict_probability(self, features: dict[str, Any]) -> float:
        artifact = self.artifact
        if artifact is None:
            return heuristic_risk_score(features)
        model = artifact["model"]
        feature_columns = artifact["feature_columns"]
        frame = pd.DataFrame([{column: features.get(column) for column in feature_columns}])
        probabilities = model.predict_proba(frame)
        return float(
            probabilities[:, 1][0] if probabilities.shape[1] > 1 else probabilities[:, 0][0]
        )

    def _top_drivers(self, features: dict[str, Any]) -> list[dict[str, float | str]]:
        artifact = self.artifact
        if artifact is None:
            return heuristic_drivers(features)
        frame = pd.DataFrame(
            [{column: features.get(column) for column in artifact["feature_columns"]}]
        )
        return explain_client(artifact["model"], frame)

    @staticmethod
    def _heuristic_opportunity(features: dict[str, Any]) -> float:
        external_ratio = float(features.get("external_asset_ratio", 0.0) or 0.0)
        income = float(features.get("household_income", 0.0) or 0.0)
        income_signal = min(income / 1_000_000, 1.0)
        return external_ratio * 0.75 + income_signal * 0.25


def heuristic_risk_score(features: dict[str, Any]) -> float:
    withdrawal = float(features.get("withdrawal_to_aum_ratio", 0.0) or 0.0)
    aum_change = float(features.get("aum_90d_change_pct", 0.0) or 0.0)
    advisor = float(features.get("advisor_engagement_score", 0.5) or 0.5)
    digital = float(features.get("digital_engagement_score", 0.5) or 0.5)
    sentiment = float(features.get("avg_sentiment_score", 0.5) or 0.5)
    review_age = float(features.get("days_since_last_review", 90) or 90)
    score = (
        min(withdrawal * 12, 1.0) * 0.28
        + max(-aum_change / 0.15, 0.0) * 0.24
        + (1 - advisor) * 0.22
        + (1 - digital) * 0.12
        + (1 - sentiment) * 0.08
        + min(review_age / 365, 1.0) * 0.06
    )
    return max(0.0, min(1.0, score))


def heuristic_drivers(features: dict[str, Any]) -> list[dict[str, float | str]]:
    candidates = [
        (
            "withdrawal_to_aum_ratio",
            float(features.get("withdrawal_to_aum_ratio", 0.0) or 0.0) * 12,
        ),
        (
            "negative_aum_momentum",
            max(-float(features.get("aum_90d_change_pct", 0.0) or 0.0) / 0.15, 0.0),
        ),
        ("low_advisor_engagement", 1 - float(features.get("advisor_engagement_score", 0.5) or 0.5)),
        ("low_digital_engagement", 1 - float(features.get("digital_engagement_score", 0.5) or 0.5)),
        ("low_sentiment", 1 - float(features.get("avg_sentiment_score", 0.5) or 0.5)),
    ]
    ordered = sorted(candidates, key=lambda item: item[1], reverse=True)[:5]
    total = sum(max(value, 0.0) for _, value in ordered) or 1.0
    return [
        {
            "feature": name,
            "importance": round(max(value, 0.0) / total, 6),
            "direction": "increases_risk",
        }
        for name, value in ordered
    ]


def risk_tier(score: float) -> str:
    if score >= 0.75:
        return "critical"
    if score >= 0.55:
        return "high"
    if score >= 0.30:
        return "medium"
    return "low"


def recommended_actions(
    risk_score: float,
    opportunity_score: float,
    top_drivers: list[dict[str, float | str]],
) -> list[str]:
    driver_names = {str(driver["feature"]) for driver in top_drivers[:3]}
    actions: list[str] = []
    if risk_score >= 0.55:
        actions.append("Schedule a senior-advisor retention call within 48 hours.")
    if "negative_aum_momentum" in driver_names or "withdrawal_to_aum_ratio" in driver_names:
        actions.append("Review recent outflows and prepare a portfolio performance discussion.")
    if "low_advisor_engagement" in driver_names:
        actions.append("Create a documented follow-up plan with next-best meeting agenda.")
    if "low_digital_engagement" in driver_names:
        actions.append("Offer digital onboarding support and personalized portal walkthrough.")
    if opportunity_score >= 0.45:
        actions.append("Open an asset consolidation conversation focused on outside holdings.")
    if not actions:
        actions.append("Continue standard review cadence and monitor engagement trends.")
    return actions


def load_artifact(path: str | Path) -> dict[str, Any]:
    try:
        import joblib  # type: ignore

        return joblib.load(path)
    except Exception:
        import pickle

        with Path(path).open("rb") as handle:
            return pickle.load(handle)
