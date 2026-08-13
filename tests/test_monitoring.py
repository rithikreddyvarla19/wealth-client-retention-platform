from __future__ import annotations

import pandas as pd

from monitoring.drift import detect_feature_drift, population_stability_index


def test_psi_is_low_for_identical_distribution() -> None:
    series = pd.Series([1, 2, 3, 4, 5])

    assert population_stability_index(series, series) < 0.01


def test_drift_report_flags_changed_feature() -> None:
    reference = pd.DataFrame(
        {"total_aum": [100, 110, 120, 130, 140], "segment": ["a", "a", "b", "b", "b"]}
    )
    current = pd.DataFrame(
        {"total_aum": [400, 410, 420, 430, 440], "segment": ["c", "c", "c", "b", "b"]}
    )

    report = detect_feature_drift(reference, current)

    assert report.status in {"warn", "fail"}
    assert report.drifted_feature_rate > 0
