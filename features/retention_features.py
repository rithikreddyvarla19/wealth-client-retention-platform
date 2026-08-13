from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(slots=True)
class RetentionFeatureBuilder:
    as_of_date: str = "2026-06-01"
    recent_window_days: int = 90

    @property
    def as_of_timestamp(self) -> pd.Timestamp:
        return pd.Timestamp(self.as_of_date)

    def build(self, data: dict[str, pd.DataFrame]) -> pd.DataFrame:
        crm = self._prepare_crm(data["crm"])
        aum = self._prepare_aum(data["aum"])
        tx = self._transaction_features(data["transactions"])
        advisor = self._advisor_features(data["advisor_interactions"])
        marketing = self._marketing_features(data["marketing_engagement"])
        demographics = data["demographics"].copy()

        frame = (
            crm.merge(aum, on="client_id", how="left")
            .merge(tx, on="client_id", how="left")
            .merge(advisor, on="client_id", how="left")
            .merge(marketing, on="client_id", how="left")
            .merge(demographics, on="client_id", how="left")
        )
        frame = frame.fillna(
            {
                "transaction_count_90d": 0,
                "withdrawal_amount_90d": 0,
                "deposit_amount_90d": 0,
                "advisor_touch_count_180d": 0,
                "avg_sentiment_score": 0.5,
                "follow_up_rate": 0.0,
                "days_since_last_interaction": 999,
                "email_open_rate": 0.0,
                "webinar_attendance_count": 0,
                "portal_login_30d": 0,
                "mobile_app_sessions_30d": 0,
                "campaign_click_rate": 0.0,
            }
        )
        return self._derive_scores(frame)

    def _prepare_crm(self, crm: pd.DataFrame) -> pd.DataFrame:
        crm = crm.copy()
        crm["client_since"] = pd.to_datetime(crm["client_since"])
        crm["last_review_date"] = pd.to_datetime(crm["last_review_date"])
        crm["tenure_years"] = (self.as_of_timestamp - crm["client_since"]).dt.days / 365.25
        crm["days_since_last_review"] = (self.as_of_timestamp - crm["last_review_date"]).dt.days
        return crm

    @staticmethod
    def _prepare_aum(aum: pd.DataFrame) -> pd.DataFrame:
        aum = aum.copy()
        allocation_cols = ["equity_pct", "fixed_income_pct", "alternatives_pct", "cash_pct"]
        hhi = np.square(aum[allocation_cols]).sum(axis=1)
        aum["portfolio_diversification_score"] = (1.0 - hhi).clip(lower=0.0, upper=1.0)
        denominator = (aum["total_aum"] + aum["external_assets_estimate"]).replace(0, np.nan)
        aum["external_asset_ratio"] = (aum["external_assets_estimate"] / denominator).fillna(0.0)
        return aum

    def _transaction_features(self, transactions: pd.DataFrame) -> pd.DataFrame:
        tx = transactions.copy()
        tx["transaction_date"] = pd.to_datetime(tx["transaction_date"])
        tx["days_since_transaction"] = (self.as_of_timestamp - tx["transaction_date"]).dt.days
        recent = tx[tx["days_since_transaction"].between(0, self.recent_window_days)]
        if recent.empty:
            return pd.DataFrame(
                columns=[
                    "client_id",
                    "transaction_count_90d",
                    "withdrawal_amount_90d",
                    "deposit_amount_90d",
                    "net_flow_90d",
                    "days_since_last_transaction",
                ]
            )
        grouped = recent.groupby("client_id")
        result = grouped.size().rename("transaction_count_90d").to_frame()
        withdrawals = (
            recent[recent["transaction_type"] == "withdrawal"]
            .groupby("client_id")["amount"]
            .sum()
            .rename("withdrawal_amount_90d")
        )
        deposits = (
            recent[recent["transaction_type"] == "deposit"]
            .groupby("client_id")["amount"]
            .sum()
            .rename("deposit_amount_90d")
        )
        result = result.join(withdrawals, how="left").join(deposits, how="left").fillna(0.0)
        result["net_flow_90d"] = result["deposit_amount_90d"] - result["withdrawal_amount_90d"]
        result["days_since_last_transaction"] = grouped["days_since_transaction"].min()
        return result.reset_index()

    def _advisor_features(self, interactions: pd.DataFrame) -> pd.DataFrame:
        interactions = interactions.copy()
        interactions["interaction_date"] = pd.to_datetime(interactions["interaction_date"])
        interactions["days_since_interaction"] = (
            self.as_of_timestamp - interactions["interaction_date"]
        ).dt.days
        recent = interactions[interactions["days_since_interaction"].between(0, 180)].copy()
        if recent.empty:
            return pd.DataFrame(
                columns=[
                    "client_id",
                    "advisor_touch_count_180d",
                    "avg_sentiment_score",
                    "follow_up_rate",
                    "days_since_last_interaction",
                ]
            )
        recent["follow_up_completed"] = (
            recent["follow_up_completed"].astype(str).str.lower().isin(["true", "1", "yes"])
        )
        grouped = recent.groupby("client_id")
        result = grouped.size().rename("advisor_touch_count_180d").to_frame()
        result["avg_sentiment_score"] = grouped["sentiment_score"].mean()
        result["follow_up_rate"] = grouped["follow_up_completed"].mean()
        result["days_since_last_interaction"] = grouped["days_since_interaction"].min()
        return result.reset_index()

    @staticmethod
    def _marketing_features(marketing: pd.DataFrame) -> pd.DataFrame:
        marketing = marketing.copy()
        marketing["digital_engagement_score"] = (
            marketing["email_open_rate"].clip(0, 1) * 0.30
            + _minmax(marketing["portal_login_30d"]) * 0.30
            + _minmax(marketing["mobile_app_sessions_30d"]) * 0.25
            + marketing["campaign_click_rate"].clip(0, 1) * 0.15
        )
        return marketing

    @staticmethod
    def _derive_scores(frame: pd.DataFrame) -> pd.DataFrame:
        frame = frame.copy()
        frame["withdrawal_to_aum_ratio"] = frame["withdrawal_amount_90d"] / frame[
            "total_aum"
        ].replace(0, np.nan)
        frame["withdrawal_to_aum_ratio"] = frame["withdrawal_to_aum_ratio"].fillna(0.0)
        frame["advisor_engagement_score"] = (
            _inverse_minmax(frame["days_since_last_interaction"]) * 0.35
            + _minmax(frame["advisor_touch_count_180d"]) * 0.25
            + frame["avg_sentiment_score"].clip(0, 1) * 0.25
            + frame["follow_up_rate"].clip(0, 1) * 0.15
        )
        frame["aum_momentum_score"] = (
            frame["aum_90d_change_pct"].clip(-0.25, 0.25) * 0.65
            + frame["aum_365d_change_pct"].clip(-0.40, 0.40) * 0.35
        )
        frame["consolidation_opportunity_score"] = (
            frame["external_asset_ratio"].clip(0, 1) * 0.70
            + _minmax(frame["household_income"]) * 0.20
            + (1 - frame["portfolio_diversification_score"].clip(0, 1)) * 0.10
        ).clip(0, 1)
        frame["relationship_health_score"] = (
            frame["advisor_engagement_score"] * 0.45
            + frame["digital_engagement_score"] * 0.25
            + frame["portfolio_diversification_score"] * 0.15
            + (frame["aum_momentum_score"] + 0.4).clip(0, 1) * 0.15
        ).clip(0, 1)
        frame["high_value_client"] = (frame["total_aum"] >= 1_000_000).astype(int)
        return frame


def build_feature_frame(
    data: dict[str, pd.DataFrame], as_of_date: str = "2026-06-01"
) -> pd.DataFrame:
    return RetentionFeatureBuilder(as_of_date=as_of_date).build(data)


def _minmax(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce").fillna(0.0).astype(float)
    span = values.max() - values.min()
    if span == 0:
        return pd.Series(np.zeros(len(values)), index=values.index)
    return (values - values.min()) / span


def _inverse_minmax(series: pd.Series) -> pd.Series:
    return 1.0 - _minmax(series)


def feature_columns(frame: pd.DataFrame, target_column: str = "attrition_90d") -> list[str]:
    excluded = {
        target_column,
        "client_id",
        "advisor_id",
        "client_since",
        "last_review_date",
        "last_campaign_response",
        "occupation",
    }
    return [column for column in frame.columns if column not in excluded]


def as_scoring_record(row: pd.Series | dict[str, Any]) -> dict[str, Any]:
    payload = row.to_dict() if isinstance(row, pd.Series) else dict(row)
    payload.pop("attrition_90d", None)
    return payload
