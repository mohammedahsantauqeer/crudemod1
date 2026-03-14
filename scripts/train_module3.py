from __future__ import annotations

import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.modeling.trainer import train_and_compare_models


def main() -> None:
    summary = train_and_compare_models()
    comparison = summary["comparison"]
    print(f"Best model: {summary['best_model_name']}")
    print(f"Compared models: {len(comparison)}")
    print(f"Test range: {summary['test_index_start']} -> {summary['test_index_end']}")


if __name__ == "__main__":
    main()