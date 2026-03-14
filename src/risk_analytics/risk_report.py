from __future__ import annotations

import time
from pathlib import Path
import sys

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.feature_engineering.feature_pipeline import FEATURES_ARTIFACT_PATH, build_and_save_features
from src.modeling.artifacts import MODELS_PATH, TRAINING_SUMMARY_PATH
from src.modeling.garch_model import fit_garch, generate_volatility_features
from src.modeling.lstm_model import LSTMForecaster
from src.risk_analytics.confidence_intervals import (
    compute_confidence_intervals,
    save_confidence_intervals,
    update_predictions_db,
)
from src.risk_analytics.event_probabilities import compute_event_probabilities, save_event_probabilities
from src.risk_analytics.fan_chart import (
    compute_fan_chart_data,
    plot_fan_chart,
    plot_sample_paths,
    save_fan_chart_data,
)
from src.risk_analytics.monte_carlo import get_simulation_returns, simulate_paths
from src.risk_analytics.stress_testing import (
    plot_stress_test_comparison,
    run_all_stress_tests,
    save_stress_test_results,
)
from src.risk_analytics.var_calculator import compute_cvar, compute_var, save_cvar_table, save_var_table


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE5_DIR = PROJECT_ROOT / "data" / "module5"
MODULE5_PLOTS_DIR = MODULE5_DIR / "plots"
SIMULATION_SUMMARY_PATH = MODULE5_DIR / "simulation_summary.joblib"
RISK_REPORT_SUMMARY_PATH = MODULE5_DIR / "risk_report_summary.txt"


def _load_features() -> pd.DataFrame:
    if FEATURES_ARTIFACT_PATH.exists():
        return joblib.load(FEATURES_ARTIFACT_PATH)
    return build_and_save_features().df


def _load_module3_bundle() -> dict[str, object]:
    if not MODELS_PATH.exists():
        raise FileNotFoundError("Module 3 models not found. Train Module 3 first.")
    tests_root = PROJECT_ROOT / "tests"
    if tests_root.exists() and str(tests_root) not in sys.path:
        sys.path.insert(0, str(tests_root))
    return joblib.load(MODELS_PATH)


def _load_training_summary() -> dict[str, object]:
    if not TRAINING_SUMMARY_PATH.exists():
        raise FileNotFoundError("Module 3 training summary not found. Train Module 3 first.")
    return joblib.load(TRAINING_SUMMARY_PATH)


def _derive_market_inputs() -> dict[str, object]:
    bundle = _load_module3_bundle()
    summary = _load_training_summary()
    feature_df = _load_features()
    latest = feature_df[feature_df["target_return_1d"].isna()].tail(1).copy()
    if latest.empty:
        raise ValueError("No latest unlabeled feature row available for risk analysis")

    returns = feature_df["wti_return_1d"].dropna()
    garch_model = fit_garch(returns, "2020-12-31")
    latest["garch_volatility"] = float(
        generate_volatility_features(returns, garch_model, "2020-12-31").reindex(feature_df.index).ffill().iloc[-1]
    )

    feature_columns = bundle["feature_columns"]
    lstm_feature_columns = bundle.get("lstm_feature_columns", feature_columns)
    xgb_pred = float(bundle["xgb_regressor"].predict(latest[feature_columns])[0])

    history = feature_df[feature_df["target_return_1d"].notna()].copy()
    returns_hist = history["wti_return_1d"].dropna()
    history["garch_volatility"] = generate_volatility_features(returns_hist, fit_garch(returns_hist, "2020-12-31"), "2020-12-31").reindex(history.index).ffill().bfill()
    scaler = bundle["lstm_scaler"]
    lstm_config = bundle["lstm_config"]
    history_plus_live = pd.concat([history.tail(lstm_config["window_size"]), latest])
    seq_scaled = scaler.transform(history_plus_live[lstm_feature_columns])
    seq = torch.tensor(seq_scaled[-lstm_config["window_size"] :], dtype=torch.float32).unsqueeze(0)

    lstm = LSTMForecaster(
        input_size=bundle["lstm_input_size"],
        hidden_size_1=lstm_config["hidden_size_1"],
        hidden_size_2=lstm_config["hidden_size_2"],
        dropout=lstm_config["dropout"],
    )
    lstm.load_state_dict(bundle["lstm_state_dict"])
    lstm.eval()
    with torch.no_grad():
        lstm_pred = float(lstm(seq).item())

    w1, w2 = tuple(summary.get("ensemble_weights", bundle.get("ensemble_weights", (0.5, 0.5))))
    predicted_return = float((w1 * xgb_pred) + (w2 * lstm_pred))
    current_price = float(latest["wti_close"].iloc[0])
    garch_volatility = float(latest["garch_volatility"].iloc[0])
    recent_mean_return = float(returns.tail(252).mean())
    recent_realized_vol = float(returns.tail(252).std())
    realized_2023_2026 = float(returns.loc["2023-01-01":].std())

    raw_garch_variance = None
    raw_garch_volatility = None
    if getattr(garch_model, "fitted", True) is False:
        raw_garch_volatility = float(garch_model.conditional_volatility.iloc[-1])
    else:
        forecast = garch_model.forecast(horizon=1, reindex=False)
        raw_garch_variance = float(forecast.variance.values[-1, 0])
        raw_garch_volatility = float(raw_garch_variance**0.5)

    adjusted_volatility = garch_volatility
    if recent_realized_vol > 0 and garch_volatility > recent_realized_vol * 2.0:
        adjusted_volatility = recent_realized_vol

    raw_predicted_return = predicted_return
    min_drift = recent_mean_return - (3.0 * recent_realized_vol)
    max_drift = recent_mean_return + (3.0 * recent_realized_vol)
    adjusted_predicted_return = float(np.clip(predicted_return, min_drift, max_drift))

    prediction_date = pd.Timestamp(latest.index[0]).date().isoformat()
    target_date = (pd.Timestamp(latest.index[0]) + pd.offsets.BDay(1)).date().isoformat()

    return {
        "current_price": current_price,
        "predicted_return": raw_predicted_return,
        "predicted_return_used": adjusted_predicted_return,
        "garch_volatility": garch_volatility,
        "volatility_used": adjusted_volatility,
        "raw_garch_variance": raw_garch_variance,
        "raw_garch_volatility": raw_garch_volatility,
        "recent_mean_return": recent_mean_return,
        "recent_realized_vol": recent_realized_vol,
        "realized_2023_2026": realized_2023_2026,
        "min_drift": min_drift,
        "max_drift": max_drift,
        "ensemble_weights": (float(w1), float(w2)),
        "prediction_date": prediction_date,
        "target_date": target_date,
    }


def _ensure_dirs() -> None:
    MODULE5_DIR.mkdir(parents=True, exist_ok=True)
    MODULE5_PLOTS_DIR.mkdir(parents=True, exist_ok=True)


def _save_simulation_summary(summary: dict[str, object]) -> None:
    joblib.dump(summary, SIMULATION_SUMMARY_PATH)


def _plot_var_horizon_comparison(var_df: pd.DataFrame, save_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    for confidence in sorted(var_df["confidence"].unique()):
        subset = var_df[var_df["confidence"] == confidence]
        plt.plot(subset["horizon"], subset["var_pct"], marker="o", linewidth=2, label=f"VaR {int(confidence*100)}%")
    plt.xlabel("Horizon (days)")
    plt.ylabel("Loss (%)")
    plt.title("VaR Horizon Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def _plot_return_distribution(simulation_returns: np.ndarray, save_path: Path) -> None:
    plt.figure(figsize=(10, 6))
    plt.hist(simulation_returns[:, 0], bins=60, color="#0284c7", alpha=0.85)
    plt.xlabel("1-day total return")
    plt.ylabel("Frequency")
    plt.title("Simulated 1-Day Return Distribution")
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()


def _format_summary_text(
    current_price: float,
    raw_predicted_return: float,
    adjusted_predicted_return: float,
    min_drift: float,
    max_drift: float,
    garch_volatility: float,
    volatility_used: float,
    recent_realized_vol: float,
    var_df: pd.DataFrame,
    cvar_df: pd.DataFrame,
    ci_df: pd.DataFrame,
    event_df: pd.DataFrame,
    stress_df: pd.DataFrame,
    elapsed_seconds: float,
) -> str:
    def _pivot_metric(df: pd.DataFrame, value_col: str) -> dict[tuple[int, float], float]:
        return {
            (int(row.horizon), float(row.confidence)): float(getattr(row, value_col))
            for row in df.itertuples(index=False)
        }

    var_map = _pivot_metric(var_df, "var_pct")
    cvar_map = _pivot_metric(cvar_df, "cvar_pct")
    ci95 = {int(row.horizon): row for row in ci_df[ci_df["ci_level"] == 0.95].itertuples(index=False)}
    event5 = event_df[event_df["horizon"] == 5].set_index("event")["probability_pct"].to_dict()
    stress_map = stress_df.set_index("scenario")["var_95_5d"].to_dict()
    drift_note = (
        "Note: Raw prediction exceeded ±3σ of recent daily returns and was capped for simulation stability."
        if abs(adjusted_predicted_return - raw_predicted_return) > 1e-12
        else "Note: Raw prediction was within ±3σ bounds — used as-is."
    )
    vol_note = (
        f"Note: GARCH estimate was capped at recent realized volatility ({(garch_volatility / recent_realized_vol):.2f}x ratio exceeded 2.0x threshold)"
        if abs(volatility_used - garch_volatility) > 1e-12
        else "Note: Raw GARCH volatility was within the 2.0x realized-vol threshold — used as-is."
    )

    return f"""═══════════════════════════════════════════
MODULE 5 — MONTE CARLO RISK ANALYSIS
═══════════════════════════════════════════

Current WTI Price: ${current_price:.4f}
Raw Model Predicted Return: {raw_predicted_return:+.2%}
Adjusted Predicted Return (used in simulation): {adjusted_predicted_return:+.2%}
Drift bounds (mean ± 3σ): [{min_drift:+.2%}, {max_drift:+.2%}]
{drift_note}
Raw GARCH Volatility: {garch_volatility:.4f}
Adjusted Volatility (used in simulation): {volatility_used:.4f}
{vol_note}
Simulations: 10,000 × 30 days

VALUE AT RISK (Baseline)
─────────────────────────
Horizon  | VaR(95%)  | VaR(99%)
1-day    |   {var_map[(1, 0.95)]:.2f}%  |   {var_map[(1, 0.99)]:.2f}%
5-day    |   {var_map[(5, 0.95)]:.2f}%  |   {var_map[(5, 0.99)]:.2f}%
10-day   |   {var_map[(10, 0.95)]:.2f}%  |   {var_map[(10, 0.99)]:.2f}%
30-day   |   {var_map[(30, 0.95)]:.2f}%  |   {var_map[(30, 0.99)]:.2f}%

EXPECTED SHORTFALL (CVaR)
─────────────────────────
Horizon  | CVaR(95%) | CVaR(99%)
1-day    |   {cvar_map[(1, 0.95)]:.2f}%  |   {cvar_map[(1, 0.99)]:.2f}%
5-day    |   {cvar_map[(5, 0.95)]:.2f}%  |   {cvar_map[(5, 0.99)]:.2f}%
10-day   |   {cvar_map[(10, 0.95)]:.2f}%  |   {cvar_map[(10, 0.99)]:.2f}%
30-day   |   {cvar_map[(30, 0.95)]:.2f}%  |   {cvar_map[(30, 0.99)]:.2f}%

CONFIDENCE INTERVALS (95%)
──────────────────────────
Horizon  | Lower     | Median    | Upper
1-day    | ${ci95[1].lower_price:.2f}    | ${ci95[1].median_price:.2f}    | ${ci95[1].upper_price:.2f}
5-day    | ${ci95[5].lower_price:.2f}    | ${ci95[5].median_price:.2f}    | ${ci95[5].upper_price:.2f}
10-day   | ${ci95[10].lower_price:.2f}    | ${ci95[10].median_price:.2f}    | ${ci95[10].upper_price:.2f}
30-day   | ${ci95[30].lower_price:.2f}    | ${ci95[30].median_price:.2f}    | ${ci95[30].upper_price:.2f}

EVENT PROBABILITIES (5-day)
───────────────────────────
P(drop > 5%):  {event5['drop > 5%']:.2f}%
P(drop > 10%): {event5['drop > 10%']:.2f}%
P(rise > 5%):  {event5['rise > 5%']:.2f}%
P(within ±2%): {event5['within ±2%']:.2f}%

STRESS TEST SUMMARY (VaR 95%, 5-day)
─────────────────────────────────────
Baseline:         {stress_map['baseline']:.2f}%
Volatility spike: {stress_map['volatility_spike']:.2f}%
Crisis:           {stress_map['crisis']:.2f}%
OPEC shock:       {stress_map['opec_shock']:.2f}%
Recession:        {stress_map['recession']:.2f}%
Calm market:      {stress_map['calm_market']:.2f}%

ARTIFACTS SAVED
───────────────
CSVs:    data/module5/*.csv
Plots:   data/module5/plots/*.png
Summary: data/module5/risk_report_summary.txt
DB:      predictions.confidence_interval_low/high updated

Total time: {elapsed_seconds:.1f} seconds
═══════════════════════════════════════════
"""


def run_full_risk_analysis() -> dict[str, object]:
    start = time.time()
    _ensure_dirs()
    inputs = _derive_market_inputs()
    current_price = float(inputs["current_price"])
    raw_predicted_return = float(inputs["predicted_return"])
    predicted_return = float(inputs.get("predicted_return_used", raw_predicted_return))
    garch_volatility = float(inputs["garch_volatility"])
    volatility_used = float(inputs.get("volatility_used", garch_volatility))

    print("=== GARCH SCALE DIAGNOSTIC ===")
    print(f"Raw GARCH forecast variance (arch scale): {inputs.get('raw_garch_variance')}")
    print(f"Raw GARCH forecast volatility (arch scale): {inputs.get('raw_garch_volatility')}")
    print(f"Raw GARCH volatility from artifact path: {garch_volatility:.6f}")
    print(f"Actual daily return std (2023-2026): {float(inputs.get('realized_2023_2026', float('nan'))):.6f}")
    print(f"Actual daily return std (last 252 obs): {float(inputs.get('recent_realized_vol', float('nan'))):.6f}")
    if float(inputs.get('recent_realized_vol', 0.0)) > 0:
        print(f"Ratio raw/live to realized_1y: {garch_volatility / float(inputs['recent_realized_vol']):.2f}x")
    if volatility_used != garch_volatility:
        print(f"WARNING: GARCH volatility ({garch_volatility:.6f}) is implausibly high versus recent realized volatility.")
        print(f"Using recent realized volatility instead: {volatility_used:.6f}")
    print(f"Recent mean return (last 252 obs): {float(inputs.get('recent_mean_return', float('nan'))):+.6f}")
    print(f"Allowed drift range (±3σ): [{float(inputs.get('min_drift', float('nan'))):+.6f}, {float(inputs.get('max_drift', float('nan'))):+.6f}]")
    if predicted_return != raw_predicted_return:
        print(f"WARNING: Predicted return ({raw_predicted_return:+.6f}) exceeds ±3σ range and was capped for Monte Carlo stability.")
    print(f"Raw model predicted return: {raw_predicted_return:+.6f}")
    print(f"Adjusted predicted return (used in simulation): {predicted_return:+.6f}")
    print(f"Value passed to simulate_paths: {volatility_used:.6f}")

    print(f"Current price: ${current_price:.4f}, Predicted return: {predicted_return:+.4%}, GARCH vol used: {volatility_used:.4f}")

    paths = simulate_paths(current_price, predicted_return, volatility_used, n_simulations=10000, n_days=30, random_seed=42)
    simulation_returns = get_simulation_returns(paths)
    print("Simulated 10,000 paths × 30 days")

    var_df = compute_var(simulation_returns, current_price=current_price)
    cvar_df = compute_cvar(simulation_returns, current_price=current_price)
    save_var_table(var_df, str(MODULE5_DIR / "var_table.csv"))
    save_cvar_table(cvar_df, str(MODULE5_DIR / "cvar_table.csv"))
    print(f"VaR(95%, 1-day) = {var_df[(var_df['horizon'] == 1) & (var_df['confidence'] == 0.95)]['var_pct'].iloc[0]:.2f}%")
    print(f"CVaR(95%, 1-day) = {cvar_df[(cvar_df['horizon'] == 1) & (cvar_df['confidence'] == 0.95)]['cvar_pct'].iloc[0]:.2f}%")

    ci_df = compute_confidence_intervals(paths)
    save_confidence_intervals(ci_df, str(MODULE5_DIR / "confidence_intervals.csv"))
    updated_rows = update_predictions_db(ci_df)
    day1_95 = ci_df[(ci_df["horizon"] == 1) & (ci_df["ci_level"] == 0.95)].iloc[0]
    print(f"95% CI for Day 1: [${day1_95['lower_price']:.2f}, ${day1_95['upper_price']:.2f}] (updated {updated_rows} prediction rows)")

    event_df = compute_event_probabilities(simulation_returns)
    save_event_probabilities(event_df, str(MODULE5_DIR / "event_probabilities.csv"))
    event_drop_5 = event_df[(event_df["horizon"] == 5) & (event_df["event"] == "drop > 5%")] ["probability_pct"].iloc[0]
    print(f"P(drop > 5%, 5-day) = {event_drop_5:.2f}%")

    fan_df = compute_fan_chart_data(paths)
    save_fan_chart_data(fan_df, str(MODULE5_DIR / "fan_chart_data.csv"))
    plot_fan_chart(fan_df, current_price, str(MODULE5_PLOTS_DIR / "fan_chart.png"))
    plot_sample_paths(paths, n_sample=100, save_path=str(MODULE5_PLOTS_DIR / "path_samples.png"))
    print("Fan chart generated")

    stress_df = run_all_stress_tests(current_price, predicted_return, volatility_used, n_simulations=10000, n_days=30)
    save_stress_test_results(stress_df, str(MODULE5_DIR / "stress_test_results.csv"))
    plot_stress_test_comparison(stress_df, str(MODULE5_PLOTS_DIR / "stress_test_comparison.png"))
    print(f"Stress tests completed. Worst case (crisis): VaR(95%, 5-day) = {stress_df.loc[stress_df['scenario'] == 'crisis', 'var_95_5d'].iloc[0]:.2f}%")

    _plot_var_horizon_comparison(var_df, MODULE5_PLOTS_DIR / "var_horizon_comparison.png")
    _plot_return_distribution(simulation_returns, MODULE5_PLOTS_DIR / "return_distribution.png")

    elapsed = time.time() - start
    summary_payload = {
    "inputs": inputs,
    "volatility_used": volatility_used,
        "paths_shape": paths.shape,
        "var_table": var_df,
        "cvar_table": cvar_df,
        "confidence_intervals": ci_df,
        "event_probabilities": event_df,
        "fan_chart_data": fan_df,
        "stress_test_results": stress_df,
        "elapsed_seconds": elapsed,
    }
    _save_simulation_summary(summary_payload)

    summary_text = _format_summary_text(
        current_price,
    raw_predicted_return,
    predicted_return,
    float(inputs.get("min_drift", 0.0)),
    float(inputs.get("max_drift", 0.0)),
        garch_volatility,
        volatility_used,
        float(inputs.get("recent_realized_vol", 0.0)),
        var_df,
        cvar_df,
        ci_df,
        event_df,
        stress_df,
        elapsed,
    )
    RISK_REPORT_SUMMARY_PATH.write_text(summary_text, encoding="utf-8")
    print(summary_text)

    return summary_payload