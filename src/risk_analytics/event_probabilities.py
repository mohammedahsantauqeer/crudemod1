from __future__ import annotations

from pathlib import Path

import pandas as pd


def compute_event_probabilities(
    simulation_returns,
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    horizons = horizons or [1, 5, 10, 30]
    event_defs = [
        ("drop > 2%", lambda r: r < -0.02),
        ("drop > 5%", lambda r: r < -0.05),
        ("drop > 10%", lambda r: r < -0.10),
        ("rise > 2%", lambda r: r > 0.02),
        ("rise > 5%", lambda r: r > 0.05),
        ("rise > 10%", lambda r: r > 0.10),
        ("within ±1%", lambda r: (r >= -0.01) & (r <= 0.01)),
        ("within ±2%", lambda r: (r >= -0.02) & (r <= 0.02)),
    ]
    rows: list[dict[str, float | int | str]] = []
    for horizon in horizons:
        horizon_returns = simulation_returns[:, horizon - 1]
        for name, fn in event_defs:
            probability = float(fn(horizon_returns).mean() * 100.0)
            rows.append({"horizon": horizon, "event": name, "probability_pct": probability})
    return pd.DataFrame(rows)


def save_event_probabilities(df: pd.DataFrame, path: str = "data/module5/event_probabilities.csv") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)