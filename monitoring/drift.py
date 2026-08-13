from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

EPSILON = 1e-8


@dataclass(slots=True)
class FeatureDrift:
    feature: str
    psi: float
    status: str
    details: dict[str, Any]


@dataclass(slots=True)
class DriftReport:
    dataset: str
    features: list[FeatureDrift]

    @property
    def drifted_feature_rate(self) -> float:
        if not self.features:
            return 0.0
        drifted = sum(feature.status in {"warn", "fail"} for feature in self.features)
        return round(drifted / len(self.features), 6)

    @property
    def status(self) -> str:
        if any(feature.status == "fail" for feature in self.features):
            return "fail"
        if any(feature.status == "warn" for feature in self.features):
            return "warn"
        return "pass"

    def to_dict(self) -> dict[str, Any]:
        return {
            "dataset": self.dataset,
            "status": self.status,
            "drifted_feature_rate": self.drifted_feature_rate,
            "features": [
                {
                    "feature": feature.feature,
                    "psi": feature.psi,
                    "status": feature.status,
                    "details": feature.details,
                }
                for feature in self.features
            ],
        }


def detect_feature_drift(
    reference: pd.DataFrame,
    current: pd.DataFrame,
    dataset: str = "retention_features",
    warning_threshold: float = 0.10,
    critical_threshold: float = 0.25,
) -> DriftReport:
    common = [column for column in reference.columns if column in current.columns]
    results: list[FeatureDrift] = []
    for column in common:
        if column in {"client_id", "advisor_id"}:
            continue
        psi = population_stability_index(reference[column], current[column])
        if psi >= critical_threshold:
            status = "fail"
        elif psi >= warning_threshold:
            status = "warn"
        else:
            status = "pass"
        results.append(
            FeatureDrift(
                feature=column,
                psi=psi,
                status=status,
                details={
                    "warning_threshold": warning_threshold,
                    "critical_threshold": critical_threshold,
                },
            )
        )
    return DriftReport(dataset=dataset, features=results)


def population_stability_index(reference: pd.Series, current: pd.Series, bins: int = 10) -> float:
    if pd.api.types.is_numeric_dtype(reference) and pd.api.types.is_numeric_dtype(current):
        expected, actual = _numeric_distribution(reference, current, bins=bins)
    else:
        expected, actual = _categorical_distribution(reference, current)
    values = (actual - expected) * np.log(actual / expected)
    return round(float(np.sum(values)), 6)


def _numeric_distribution(
    reference: pd.Series, current: pd.Series, bins: int
) -> tuple[np.ndarray, np.ndarray]:
    ref = pd.to_numeric(reference, errors="coerce").dropna().to_numpy(dtype=float)
    cur = pd.to_numeric(current, errors="coerce").dropna().to_numpy(dtype=float)
    if len(ref) == 0 or len(cur) == 0:
        return np.array([1.0]), np.array([1.0])
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 3:
        low = min(ref.min(), cur.min())
        high = max(ref.max(), cur.max())
        if low == high:
            return np.array([1.0]), np.array([1.0])
        edges = np.linspace(low, high, bins + 1)
    ref_counts, _ = np.histogram(ref, bins=edges)
    cur_counts, _ = np.histogram(cur, bins=edges)
    return _normalize(ref_counts), _normalize(cur_counts)


def _categorical_distribution(
    reference: pd.Series, current: pd.Series
) -> tuple[np.ndarray, np.ndarray]:
    ref = reference.dropna().astype(str)
    cur = current.dropna().astype(str)
    categories = sorted(set(ref.unique()) | set(cur.unique()))
    if not categories:
        return np.array([1.0]), np.array([1.0])
    ref_counts = np.array([(ref == category).sum() for category in categories], dtype=float)
    cur_counts = np.array([(cur == category).sum() for category in categories], dtype=float)
    return _normalize(ref_counts), _normalize(cur_counts)


def _normalize(counts: np.ndarray) -> np.ndarray:
    counts = counts.astype(float) + EPSILON
    return counts / counts.sum()
