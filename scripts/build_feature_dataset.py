from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering.feature_pipeline import build_and_save_features


def main() -> None:
    result = build_and_save_features()
    summary = result.summary
    print(f"Feature dataset rows: {summary['rows']}")
    print(f"Feature dataset columns: {summary['columns']}")
    print(f"Date range: {summary['start_date']} -> {summary['end_date']}")
    print(f"Total nulls: {summary['total_nulls']}")
    print(f"Target return nulls: {summary['target_return_nulls']}")


if __name__ == "__main__":
    main()