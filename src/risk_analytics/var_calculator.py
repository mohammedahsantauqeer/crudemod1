from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def compute_var(
    simulation_returns: np.ndarray,
    current_price: float,
    confidence_levels: list[float] | None = None,
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    confidence_levels = confidence_levels or [0.95, 0.99]
    horizons = horizons or [1, 5, 10, 30]
    rows: list[dict[str, float | int]] = []
    for horizon in horizons:
        horizon_returns = simulation_returns[:, horizon - 1]
        for confidence in confidence_levels:
            threshold = float(np.percentile(horizon_returns, (1.0 - confidence) * 100.0))
            var_pct = max(0.0, -threshold * 100.0)
            rows.append(
                {
                    "horizon": horizon,
                    "confidence": confidence,
                    "var_pct": var_pct,
                    "var_dollar": current_price * (var_pct / 100.0),
                }
            )
    return pd.DataFrame(rows)


def compute_cvar(
    simulation_returns: np.ndarray,
    current_price: float,
    confidence_levels: list[float] | None = None,
    horizons: list[int] | None = None,
) -> pd.DataFrame:
    confidence_levels = confidence_levels or [0.95, 0.99]
    horizons = horizons or [1, 5, 10, 30]
    rows: list[dict[str, float | int]] = []
    for horizon in horizons:
        horizon_returns = simulation_returns[:, horizon - 1]
        for confidence in confidence_levels:
            threshold = float(np.percentile(horizon_returns, (1.0 - confidence) * 100.0))
            tail = horizon_returns[horizon_returns <= threshold]
            cvar_return = float(tail.mean()) if tail.size else threshold
            cvar_pct = max(0.0, -cvar_return * 100.0)
            rows.append(
                {
                    "horizon": horizon,
                    "confidence": confidence,
                    "cvar_pct": cvar_pct,
                    "cvar_dollar": current_price * (cvar_pct / 100.0),
                }
            )
    return pd.DataFrame(rows)


def save_var_table(var_df: pd.DataFrame, path: str = "data/module5/var_table.csv") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    var_df.to_csv(path, index=False)


def save_cvar_table(cvar_df: pd.DataFrame, path: str = "data/module5/cvar_table.csv") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cvar_df.to_csv(path, index=False)