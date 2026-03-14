from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def compute_fan_chart_data(paths: np.ndarray) -> pd.DataFrame:
    percentiles = [1, 5, 10, 25, 50, 75, 90, 95, 99]
    rows: list[dict[str, float | int]] = []
    for day in range(paths.shape[1]):
        day_prices = paths[:, day]
        row = {"day": day}
        for percentile in percentiles:
            row[f"p{percentile}"] = float(np.percentile(day_prices, percentile))
        rows.append(row)
    return pd.DataFrame(rows)


def save_fan_chart_data(df: pd.DataFrame, path: str = "data/module5/fan_chart_data.csv") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def plot_fan_chart(fan_data: pd.DataFrame, current_price: float, save_path: str = "data/module5/plots/fan_chart.png") -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 6))
    x = fan_data["day"]
    plt.fill_between(x, fan_data["p1"], fan_data["p99"], alpha=0.10, color="#0ea5e9", label="99% band")
    plt.fill_between(x, fan_data["p5"], fan_data["p95"], alpha=0.15, color="#0284c7", label="95% band")
    plt.fill_between(x, fan_data["p10"], fan_data["p90"], alpha=0.22, color="#0369a1", label="90% band")
    plt.fill_between(x, fan_data["p25"], fan_data["p75"], alpha=0.30, color="#075985", label="50% band")
    plt.plot(x, fan_data["p50"], color="#082f49", linewidth=2, label="Median")
    plt.axhline(current_price, linestyle="--", color="#64748b", linewidth=1.2, label="Current price")
    plt.title("WTI Crude Oil Price Forecast — 30-Day Monte Carlo Fan Chart")
    plt.xlabel("Days ahead")
    plt.ylabel("Price ($)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def plot_sample_paths(paths: np.ndarray, n_sample: int = 100, save_path: str = "data/module5/plots/path_samples.png") -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    sample_size = min(n_sample, len(paths))
    indices = rng.choice(len(paths), size=sample_size, replace=False)
    plt.figure(figsize=(11, 6))
    for idx in indices:
        plt.plot(paths[idx], color="#38bdf8", alpha=0.10, linewidth=0.8)
    plt.plot(np.median(paths, axis=0), color="#0f172a", linewidth=2.0, label="Median path")
    plt.scatter([0], [paths[0, 0]], color="#ef4444", zorder=5, label="Current price")
    plt.xlabel("Days ahead")
    plt.ylabel("Price ($)")
    plt.title("Monte Carlo Sample Price Paths")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()