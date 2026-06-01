from __future__ import annotations

import pandas as pd

from data_quality.validation import CheckStatus, DataQualityValidator, default_quality_rules
from etl.sources import LocalFinancialDataSource


def test_crm_quality_passes_sample_data() -> None:
    data = LocalFinancialDataSource("data/sample").load_all()
    report = DataQualityValidator().validate(data["crm"], default_quality_rules()["crm"])

    assert report.status == CheckStatus.PASS
    assert report.score == 1.0


def test_quality_fails_missing_required_column() -> None:
    frame = pd.DataFrame({"client_id": ["C1", "C2"]})
    rule = default_quality_rules()["crm"]

    report = DataQualityValidator().validate(frame, rule)

    assert report.status == CheckStatus.FAIL
    assert any(check.name == "crm.required_columns" for check in report.checks)

