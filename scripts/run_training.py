from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the wealth client retention model.")
    parser.add_argument("--data-dir", default="data/sample")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument("--skip-optional-boosters", action="store_true")
    return parser.parse_args()


def main() -> None:
    from training.train import train_from_local_data

    args = parse_args()
    result = train_from_local_data(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        use_optional_boosters=not args.skip_optional_boosters,
    )
    summary_path = Path(args.output_dir) / "training_summary.json"
    summary_path.write_text(
        json.dumps(
            {
                "model_name": result.model_name,
                "metrics": result.metrics,
                "feature_columns": result.feature_columns,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Best model: {result.model_name}")
    print(f"Metrics: {result.metrics}")
    print(f"Artifacts written to {args.output_dir}")


if __name__ == "__main__":
    main()

