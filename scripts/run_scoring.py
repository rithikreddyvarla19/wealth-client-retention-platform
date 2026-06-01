from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Score sample clients for retention risk.")
    parser.add_argument("--data-dir", default="data/sample")
    parser.add_argument("--output", default="outputs/client_scores.json")
    return parser.parse_args()


def main() -> None:
    from api.scoring import RetentionScoringService
    from etl.sources import LocalFinancialDataSource
    from features.retention_features import as_scoring_record, build_feature_frame

    args = parse_args()
    features = build_feature_frame(LocalFinancialDataSource(args.data_dir).load_all())
    service = RetentionScoringService()
    scores = [
        service.score(row["client_id"], as_scoring_record(row))
        for _, row in features.iterrows()
    ]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(scores, indent=2), encoding="utf-8")
    print(f"Scores written to {output}")


if __name__ == "__main__":
    main()

