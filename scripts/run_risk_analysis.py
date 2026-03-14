from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.risk_analytics.risk_report import run_full_risk_analysis


if __name__ == "__main__":
    start = time.time()
    run_full_risk_analysis()
    elapsed = time.time() - start
    print(f"\nTotal risk analysis time: {elapsed:.1f} seconds")