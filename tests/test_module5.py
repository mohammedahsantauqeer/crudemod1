from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.database.connection import get_connection
from src.risk_analytics.confidence_intervals import compute_confidence_intervals, update_predictions_db
from src.risk_analytics.event_probabilities import compute_event_probabilities
from src.risk_analytics.fan_chart import compute_fan_chart_data, plot_fan_chart, plot_sample_paths, save_fan_chart_data
from src.risk_analytics.monte_carlo import get_simulation_returns, simulate_paths
from src.risk_analytics.stress_testing import STRESS_SCENARIOS, run_all_stress_tests
from src.risk_analytics.var_calculator import compute_cvar, compute_var, save_cvar_table, save_var_table


def _paths() -> np.ndarray:
    return simulate_paths(100.0, 0.001, 0.02, n_simulations=1000, n_days=30, random_seed=42)


def test_simulate_paths_shape() -> None:
    assert _paths().shape == (1000, 31)


def test_simulate_paths_start_price() -> None:
    assert np.allclose(_paths()[:, 0], 100.0)


def test_simulate_paths_all_positive() -> None:
    assert (_paths() > 0).all()


def test_simulate_paths_reproducible() -> None:
    p1 = simulate_paths(100.0, 0.001, 0.02, n_simulations=1000, n_days=30, random_seed=42)
    p2 = simulate_paths(100.0, 0.001, 0.02, n_simulations=1000, n_days=30, random_seed=42)
    assert np.allclose(p1, p2)


def test_simulate_paths_spread_increases() -> None:
    paths = _paths()
    assert paths[:, 30].std() > paths[:, 1].std()


def test_var_properties() -> None:
    returns = get_simulation_returns(_paths())
    var_df = compute_var(returns, current_price=100.0)
    var95_1 = var_df[(var_df["horizon"] == 1) & (var_df["confidence"] == 0.95)]["var_pct"].iloc[0]
    var99_1 = var_df[(var_df["horizon"] == 1) & (var_df["confidence"] == 0.99)]["var_pct"].iloc[0]
    var95_30 = var_df[(var_df["horizon"] == 30) & (var_df["confidence"] == 0.95)]["var_pct"].iloc[0]
    assert 0.5 < var95_1 < 15.0
    assert var99_1 > var95_1
    assert var95_30 > var95_1
    assert len(var_df) == 8


def test_cvar_greater_than_var() -> None:
    returns = get_simulation_returns(_paths())
    var_df = compute_var(returns, current_price=100.0)
    cvar_df = compute_cvar(returns, current_price=100.0)
    merged = var_df.merge(cvar_df, on=["horizon", "confidence"])
    assert (merged["cvar_pct"] >= merged["var_pct"]).all()


def test_confidence_interval_properties() -> None:
    ci_df = compute_confidence_intervals(_paths())
    assert (ci_df["lower_price"] < ci_df["upper_price"]).all()
    w95 = ci_df[ci_df["ci_level"] == 0.95].set_index("horizon")
    w99 = ci_df[ci_df["ci_level"] == 0.99].set_index("horizon")
    assert ((w99["upper_price"] - w99["lower_price"]) > (w95["upper_price"] - w95["lower_price"])).all()
    day1_99 = ci_df[(ci_df["horizon"] == 1) & (ci_df["ci_level"] == 0.99)].iloc[0]
    assert day1_99["lower_price"] < 100.0 < day1_99["upper_price"]


def test_fan_chart_properties(tmp_path: Path) -> None:
    fan_df = compute_fan_chart_data(_paths())
    pct_cols = ["p1", "p5", "p10", "p25", "p50", "p75", "p90", "p95", "p99"]
    assert (fan_df.loc[fan_df["day"] > 0, pct_cols].diff(axis=1).iloc[:, 1:] > 0).all().all()
    assert (fan_df.loc[0, pct_cols] == 100.0).all()
    assert (fan_df.loc[30, "p99"] - fan_df.loc[30, "p1"]) > (fan_df.loc[1, "p99"] - fan_df.loc[1, "p1"])
    save_fan_chart_data(fan_df, str(tmp_path / "fan_chart_data.csv"))
    plot_fan_chart(fan_df, 100.0, str(tmp_path / "fan_chart.png"))
    plot_sample_paths(_paths(), n_sample=25, save_path=str(tmp_path / "path_samples.png"))
    assert (tmp_path / "fan_chart_data.csv").exists()
    assert (tmp_path / "fan_chart.png").exists()
    assert (tmp_path / "path_samples.png").exists()


def test_stress_test_properties() -> None:
    stress_df = run_all_stress_tests(100.0, 0.001, 0.02, n_simulations=1000, n_days=30)
    assert set(stress_df["scenario"]) == set(STRESS_SCENARIOS)
    baseline = stress_df.loc[stress_df["scenario"] == "baseline", "var_95_5d"].iloc[0]
    crisis = stress_df.loc[stress_df["scenario"] == "crisis", "var_95_5d"].iloc[0]
    calm = stress_df.loc[stress_df["scenario"] == "calm_market", "var_95_5d"].iloc[0]
    assert crisis > baseline
    assert calm < baseline


def test_event_probability_properties() -> None:
    event_df = compute_event_probabilities(get_simulation_returns(_paths()))
    assert ((event_df["probability_pct"] >= 0) & (event_df["probability_pct"] <= 100)).all()
    pivot = event_df.pivot(index="horizon", columns="event", values="probability_pct")
    assert (pivot["drop > 10%"] <= pivot["drop > 5%"] + 1e-9).all()


def test_db_confidence_intervals_updated_and_files_created(tmp_path: Path) -> None:
    var_df = compute_var(get_simulation_returns(_paths()), current_price=100.0)
    cvar_df = compute_cvar(get_simulation_returns(_paths()), current_price=100.0)
    ci_df = compute_confidence_intervals(_paths())
    events_df = compute_event_probabilities(get_simulation_returns(_paths()))
    stress_df = run_all_stress_tests(100.0, 0.001, 0.02, n_simulations=1000, n_days=30)

    save_var_table(var_df, str(tmp_path / "var_table.csv"))
    save_cvar_table(cvar_df, str(tmp_path / "cvar_table.csv"))
    ci_df.to_csv(tmp_path / "confidence_intervals.csv", index=False)
    events_df.to_csv(tmp_path / "event_probabilities.csv", index=False)
    stress_df.to_csv(tmp_path / "stress_test_results.csv", index=False)

    with get_connection() as connection:
        before = connection.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()["n"]
        updated = update_predictions_db(ci_df)
        after = connection.execute("SELECT COUNT(*) AS n FROM predictions").fetchone()["n"]
        row = connection.execute(
            "SELECT confidence_interval_low, confidence_interval_high FROM predictions WHERE confidence_interval_low IS NOT NULL AND confidence_interval_high IS NOT NULL ORDER BY prediction_date DESC LIMIT 1"
        ).fetchone()

    assert (tmp_path / "var_table.csv").exists()
    assert (tmp_path / "cvar_table.csv").exists()
    assert (tmp_path / "confidence_intervals.csv").exists()
    assert (tmp_path / "event_probabilities.csv").exists()
    assert (tmp_path / "stress_test_results.csv").exists()
    assert after == before
    assert updated >= 0
    assert row is not None