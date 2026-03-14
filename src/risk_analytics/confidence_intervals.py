from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.database.connection import get_connection


def compute_confidence_intervals(
    paths,
    horizons: list[int] | None = None,
    ci_levels: list[float] | None = None,
) -> pd.DataFrame:
    import numpy as np

    horizons = horizons or [1, 5, 10, 30]
    ci_levels = ci_levels or [0.80, 0.95, 0.99]
    current_price = float(paths[0, 0])
    rows: list[dict[str, float | int]] = []
    for horizon in horizons:
        horizon_prices = paths[:, horizon]
        for ci_level in ci_levels:
            alpha = (1.0 - ci_level) / 2.0
            lower = float(np.percentile(horizon_prices, alpha * 100.0))
            median = float(np.percentile(horizon_prices, 50.0))
            upper = float(np.percentile(horizon_prices, (1.0 - alpha) * 100.0))
            rows.append(
                {
                    "horizon": horizon,
                    "ci_level": ci_level,
                    "lower_price": lower,
                    "median_price": median,
                    "upper_price": upper,
                    "lower_return": (lower - current_price) / current_price,
                    "upper_return": (upper - current_price) / current_price,
                }
            )
    return pd.DataFrame(rows)


def save_confidence_intervals(ci_df: pd.DataFrame, path: str = "data/module5/confidence_intervals.csv") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    ci_df.to_csv(path, index=False)


def update_predictions_db(ci_results: pd.DataFrame, db_path: str | None = None) -> int:
    _ = db_path
    day1_95 = ci_results[(ci_results["horizon"] == 1) & (ci_results["ci_level"] == 0.95)]
    if day1_95.empty:
        return 0
    row = day1_95.iloc[0]
    update_sql = """
        UPDATE predictions
        SET confidence_interval_low = ?, confidence_interval_high = ?
        WHERE prediction_date = (
            SELECT MAX(prediction_date)
            FROM predictions
        )
    """
    with get_connection() as connection:
        cursor = connection.execute(update_sql, (float(row["lower_price"]), float(row["upper_price"])))
        return int(cursor.rowcount if cursor.rowcount is not None else 0)