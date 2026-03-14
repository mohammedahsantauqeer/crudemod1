from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd

from src.risk_analytics.monte_carlo import get_simulation_returns, simulate_paths
from src.risk_analytics.var_calculator import compute_cvar, compute_var


STRESS_SCENARIOS = {
    "baseline": {
        "description": "Normal market conditions",
        "vol_multiplier": 1.0,
        "drift_override": None,
        "shock_day1": None,
    },
    "volatility_spike": {
        "description": "Sudden market turbulence (e.g., geopolitical tension)",
        "vol_multiplier": 2.0,
        "drift_override": None,
        "shock_day1": None,
    },
    "crisis": {
        "description": "Full market panic (e.g., March 2020 COVID crash)",
        "vol_multiplier": 2.5,
        "drift_override": -0.01,
        "shock_day1": None,
    },
    "opec_shock": {
        "description": "Sudden OPEC supply announcement",
        "vol_multiplier": 1.5,
        "drift_override": None,
        "shock_day1": -0.05,
    },
    "recession": {
        "description": "Sustained economic downturn",
        "vol_multiplier": 1.3,
        "drift_override": -0.005,
        "shock_day1": None,
    },
    "calm_market": {
        "description": "Unusually low volatility (e.g., mid-2019)",
        "vol_multiplier": 0.5,
        "drift_override": None,
        "shock_day1": None,
    },
}


def run_stress_test(
    current_price: float,
    predicted_return: float,
    garch_volatility: float,
    scenario_name: str,
    n_simulations: int = 10000,
    n_days: int = 30,
) -> dict[str, object]:
    if scenario_name not in STRESS_SCENARIOS:
        raise KeyError(f"Unknown scenario: {scenario_name}")
    scenario = STRESS_SCENARIOS[scenario_name]
    adjusted_vol = garch_volatility * float(scenario["vol_multiplier"])
    adjusted_drift = float(scenario["drift_override"]) if scenario["drift_override"] is not None else predicted_return
    seed = 42 + list(STRESS_SCENARIOS.keys()).index(scenario_name)
    paths = simulate_paths(
        current_price=current_price,
        predicted_return=adjusted_drift,
        garch_volatility=adjusted_vol,
        n_simulations=n_simulations,
        n_days=n_days,
        random_seed=seed,
        shock_day1=scenario["shock_day1"],
    )
    returns = get_simulation_returns(paths)
    var_df = compute_var(returns, current_price=current_price)
    cvar_df = compute_cvar(returns, current_price=current_price)
    return {
        "scenario": scenario_name,
        "description": scenario["description"],
        "paths": paths,
        "returns": returns,
        "var": var_df,
        "cvar": cvar_df,
        "adjusted_vol": adjusted_vol,
        "adjusted_drift": adjusted_drift,
    }


def run_all_stress_tests(
    current_price: float,
    predicted_return: float,
    garch_volatility: float,
    n_simulations: int = 10000,
    n_days: int = 30,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for scenario_name in STRESS_SCENARIOS:
        result = run_stress_test(current_price, predicted_return, garch_volatility, scenario_name, n_simulations, n_days)
        var_df = result["var"]
        cvar_df = result["cvar"]
        row = {
            "scenario": scenario_name,
            "description": result["description"],
            "var_95_5d": float(var_df[(var_df["horizon"] == 5) & (var_df["confidence"] == 0.95)]["var_pct"].iloc[0]),
            "cvar_95_5d": float(cvar_df[(cvar_df["horizon"] == 5) & (cvar_df["confidence"] == 0.95)]["cvar_pct"].iloc[0]),
            "var_99_5d": float(var_df[(var_df["horizon"] == 5) & (var_df["confidence"] == 0.99)]["var_pct"].iloc[0]),
            "cvar_99_5d": float(cvar_df[(cvar_df["horizon"] == 5) & (cvar_df["confidence"] == 0.99)]["cvar_pct"].iloc[0]),
            "var_95_30d": float(var_df[(var_df["horizon"] == 30) & (var_df["confidence"] == 0.95)]["var_pct"].iloc[0]),
            "cvar_95_30d": float(cvar_df[(cvar_df["horizon"] == 30) & (cvar_df["confidence"] == 0.95)]["cvar_pct"].iloc[0]),
        }
        rows.append(row)
    return pd.DataFrame(rows)


def save_stress_test_results(df: pd.DataFrame, path: str = "data/module5/stress_test_results.csv") -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def plot_stress_test_comparison(df: pd.DataFrame, save_path: str = "data/module5/plots/stress_test_comparison.png") -> None:
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.figure(figsize=(11, 6))
    plt.bar(df["scenario"], df["var_95_5d"], color="#0284c7", label="VaR 95% (5d)")
    plt.plot(df["scenario"], df["cvar_95_5d"], color="#dc2626", marker="o", linewidth=2, label="CVaR 95% (5d)")
    plt.xticks(rotation=20)
    plt.ylabel("Loss (%)")
    plt.title("Stress Test Comparison — 5-Day Tail Risk")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()