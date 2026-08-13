from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import pandas as pd


class CheckStatus(str, Enum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


@dataclass(slots=True)
class ValidationRule:
    dataset: str
    required_columns: list[str]
    primary_key: str | None = None
    max_missing_rate: float = 0.05
    numeric_ranges: dict[str, tuple[float | None, float | None]] = field(default_factory=dict)


@dataclass(slots=True)
class DataQualityCheck:
    name: str
    status: CheckStatus
    score: float
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "status": str(self.status),
            "score": round(float(self.score), 6),
            "details": self.details,
        }


@dataclass(slots=True)
class DataQualityReport:
    dataset: str
    checks: list[DataQualityCheck]

    @property
    def score(self) -> float:
        if not self.checks:
            return 1.0
        return round(sum(check.score for check in self.checks) / len(self.checks), 6)

    @property
    def status(self) -> CheckStatus:
        statuses = {check.status for check in self.checks}
        if CheckStatus.FAIL in statuses:
            return CheckStatus.FAIL
        if CheckStatus.WARN in statuses:
            return CheckStatus.WARN
        return CheckStatus.PASS

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "status": str(self.status),
            "score": self.score,
            "checks": [check.to_dict() for check in self.checks],
        }


class DataQualityValidator:
    def validate(self, df: pd.DataFrame, rule: ValidationRule) -> DataQualityReport:
        checks = [
            self._required_columns(df, rule),
            self._missing_values(df, rule),
            self._primary_key(df, rule),
            self._numeric_ranges(df, rule),
        ]
        return DataQualityReport(dataset=rule.dataset, checks=checks)

    @staticmethod
    def _required_columns(df: pd.DataFrame, rule: ValidationRule) -> DataQualityCheck:
        missing = sorted(set(rule.required_columns) - set(df.columns))
        score = 1.0 - min(1.0, len(missing) / max(len(rule.required_columns), 1))
        return DataQualityCheck(
            name=f"{rule.dataset}.required_columns",
            status=CheckStatus.PASS if not missing else CheckStatus.FAIL,
            score=score,
            details={"missing_columns": missing, "required_columns": rule.required_columns},
        )

    @staticmethod
    def _missing_values(df: pd.DataFrame, rule: ValidationRule) -> DataQualityCheck:
        missing_profile = {
            column: round(float(df[column].isna().mean()), 6) for column in df.columns
        }
        failing = {
            column: rate for column, rate in missing_profile.items() if rate > rule.max_missing_rate
        }
        worst_rate = max(missing_profile.values(), default=0.0)
        if not failing:
            status = CheckStatus.PASS
        elif worst_rate <= rule.max_missing_rate * 2:
            status = CheckStatus.WARN
        else:
            status = CheckStatus.FAIL
        return DataQualityCheck(
            name=f"{rule.dataset}.missing_values",
            status=status,
            score=max(0.0, 1.0 - worst_rate),
            details={
                "max_missing_rate": rule.max_missing_rate,
                "failing_columns": failing,
                "missing_profile": missing_profile,
            },
        )

    @staticmethod
    def _primary_key(df: pd.DataFrame, rule: ValidationRule) -> DataQualityCheck:
        if not rule.primary_key:
            return DataQualityCheck(
                name=f"{rule.dataset}.primary_key",
                status=CheckStatus.PASS,
                score=1.0,
                details={"skipped": True},
            )
        if rule.primary_key not in df.columns:
            return DataQualityCheck(
                name=f"{rule.dataset}.primary_key",
                status=CheckStatus.FAIL,
                score=0.0,
                details={"reason": "primary key column missing", "primary_key": rule.primary_key},
            )
        duplicate_rate = float(df[rule.primary_key].duplicated().mean()) if len(df) else 0.0
        null_rate = float(df[rule.primary_key].isna().mean()) if len(df) else 0.0
        failure_rate = max(duplicate_rate, null_rate)
        return DataQualityCheck(
            name=f"{rule.dataset}.primary_key",
            status=CheckStatus.PASS if failure_rate == 0 else CheckStatus.FAIL,
            score=max(0.0, 1.0 - failure_rate),
            details={
                "primary_key": rule.primary_key,
                "duplicate_rate": round(duplicate_rate, 6),
                "null_rate": round(null_rate, 6),
            },
        )

    @staticmethod
    def _numeric_ranges(df: pd.DataFrame, rule: ValidationRule) -> DataQualityCheck:
        violations: dict[str, dict[str, int]] = {}
        for column, (lower, upper) in rule.numeric_ranges.items():
            if column not in df.columns:
                continue
            values = pd.to_numeric(df[column], errors="coerce")
            below = int((values < lower).sum()) if lower is not None else 0
            above = int((values > upper).sum()) if upper is not None else 0
            if below or above:
                violations[column] = {"below_min": below, "above_max": above}
        status = CheckStatus.PASS if not violations else CheckStatus.FAIL
        score = 1.0 - min(1.0, len(violations) / max(len(rule.numeric_ranges), 1))
        return DataQualityCheck(
            name=f"{rule.dataset}.numeric_ranges",
            status=status,
            score=score,
            details={"violations": violations},
        )


def default_quality_rules() -> dict[str, ValidationRule]:
    return {
        "crm": ValidationRule(
            dataset="crm",
            required_columns=[
                "client_id",
                "advisor_id",
                "client_segment",
                "client_since",
                "attrition_90d",
            ],
            primary_key="client_id",
        ),
        "aum": ValidationRule(
            dataset="aum",
            required_columns=[
                "client_id",
                "total_aum",
                "external_assets_estimate",
                "accounts_count",
            ],
            primary_key="client_id",
            numeric_ranges={
                "total_aum": (0, None),
                "external_assets_estimate": (0, None),
                "accounts_count": (1, None),
            },
        ),
        "transactions": ValidationRule(
            dataset="transactions",
            required_columns=[
                "transaction_id",
                "client_id",
                "transaction_date",
                "transaction_type",
                "amount",
            ],
            primary_key="transaction_id",
            numeric_ranges={"amount": (0, None)},
        ),
    }
