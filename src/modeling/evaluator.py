from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.modeling.artifacts import ABLATION_RESULTS_PATH, MODEL_COMPARISON_PATH, PLOTS_DIR
from src.modeling.metrics import directional_accuracy, mae, rmse


def compute_metrics(y_actual, y_predicted, model_name):
    y_actual = np.asarray(y_actual, dtype=float)
    y_predicted = np.asarray(y_predicted, dtype=float)
    residuals = y_actual - y_predicted
    denom = np.where(np.abs(y_actual) < 1e-8, 1.0, np.abs(y_actual))
    ss_res = float(np.sum(residuals**2))
    ss_tot = float(np.sum((y_actual - np.mean(y_actual)) ** 2))
    return {
        "model_name": model_name,
        "rmse": rmse(y_actual, y_predicted),
        "mae": mae(y_actual, y_predicted),
        "mape": float(np.mean(np.abs(residuals) / denom)),
        "directional_accuracy": directional_accuracy(y_actual, y_predicted),
        "r_squared": 1.0 - (ss_res / ss_tot if ss_tot > 0 else 0.0),
    }


def compute_rolling_metrics(dates, y_actual, y_predicted, model_name, window=30):
    df = pd.DataFrame({"evaluation_date": pd.to_datetime(dates), "actual": y_actual, "predicted": y_predicted}).sort_values("evaluation_date")
    records = []
    for idx in range(len(df)):
        window_df = df.iloc[max(0, idx - window + 1) : idx + 1]
        records.append(
            {
                "evaluation_date": window_df["evaluation_date"].iloc[-1].date().isoformat(),
                "model_name": model_name,
                "rolling_rmse_30d": rmse(window_df["actual"], window_df["predicted"]),
                "rolling_mae_30d": mae(window_df["actual"], window_df["predicted"]),
                "directional_accuracy_30d": directional_accuracy(window_df["actual"], window_df["predicted"]),
            }
        )
    return pd.DataFrame(records)


def build_comparison_table(all_results):
    comparison = pd.DataFrame(all_results).sort_values(["rmse", "mae"]).reset_index(drop=True)
    comparison.to_csv(MODEL_COMPARISON_PATH, index=False)
    return comparison


def build_ablation_table(ablation_results):
    ablation = pd.DataFrame(ablation_results).sort_values(["model_name", "feature_subset"]).reset_index(drop=True)
    ablation.to_csv(ABLATION_RESULTS_PATH, index=False)
    return ablation


def _save_plot(name: str):
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOTS_DIR / name
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_predictions_vs_actual(dates, y_actual, y_predicted, model_name):
    plt.figure(figsize=(12, 5))
    plt.plot(dates, y_actual, label="actual")
    plt.plot(dates, y_predicted, label="predicted")
    plt.legend()
    plt.title(f"{model_name} predictions vs actual")
    return _save_plot(f"{model_name}_predictions_vs_actual.png")


def plot_residuals(y_actual, y_predicted, model_name):
    plt.figure(figsize=(8, 5))
    plt.hist(np.asarray(y_actual) - np.asarray(y_predicted), bins=40)
    plt.title(f"{model_name} residuals")
    return _save_plot(f"{model_name}_residuals.png")


def plot_feature_importance(importance_df, top_n=20):
    plt.figure(figsize=(10, 6))
    top = importance_df.head(top_n).iloc[::-1]
    plt.barh(top["feature_name"], top["importance_pct"])
    plt.title("Feature importance")
    return _save_plot("feature_importance.png")


def plot_training_curves(history, model_name):
    history_df = pd.DataFrame(history)
    plt.figure(figsize=(10, 5))
    plt.plot(history_df["epoch"], history_df["train_loss"], label="train")
    plt.plot(history_df["epoch"], history_df["val_loss"], label="val")
    plt.legend()
    plt.title(f"{model_name} training curves")
    return _save_plot(f"{model_name}_training_curves.png")


def plot_model_comparison_bar(comparison_df):
    plt.figure(figsize=(10, 5))
    plt.bar(comparison_df["model_name"], comparison_df["rmse"])
    plt.title("Model comparison (RMSE)")
    plt.xticks(rotation=30, ha="right")
    return _save_plot("model_comparison_bar.png")


def plot_rolling_rmse(dates, y_actual, y_predicted, model_name):
    rolling = compute_rolling_metrics(dates, y_actual, y_predicted, model_name)
    plt.figure(figsize=(10, 5))
    plt.plot(pd.to_datetime(rolling["evaluation_date"]), rolling["rolling_rmse_30d"])
    plt.title(f"{model_name} rolling RMSE")
    return _save_plot(f"{model_name}_rolling_rmse.png")