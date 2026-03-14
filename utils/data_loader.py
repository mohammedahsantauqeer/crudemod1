from __future__ import annotations

import sqlite3
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
MODULE3_DIR = DATA_DIR / "module3"
MODULE5_DIR = DATA_DIR / "module5"
DB_PATH = DATA_DIR / "crude_oil_forecasting.db"
FEATURES_DATASET_PATH = DATA_DIR / "features_dataset.joblib"


@st.cache_resource
def get_db_connection() -> sqlite3.Connection:
    return sqlite3.connect(str(DB_PATH), check_same_thread=False)


def _safe_csv(path: Path) -> pd.DataFrame:
    return pd.read_csv(path) if path.exists() else pd.DataFrame()


@st.cache_data(ttl=3600)
def load_model_comparison() -> pd.DataFrame:
    return _safe_csv(MODULE3_DIR / "model_comparison.csv")


@st.cache_data(ttl=3600)
def load_feature_importance() -> pd.DataFrame:
    return _safe_csv(MODULE3_DIR / "feature_importance.csv")


@st.cache_data(ttl=3600)
def load_ablation_results() -> pd.DataFrame:
    return _safe_csv(MODULE3_DIR / "ablation_results.csv")


@st.cache_data(ttl=3600)
def load_backtest_predictions() -> pd.DataFrame:
    df = _safe_csv(MODULE3_DIR / "backtest_predictions.csv")
    if "date" in df.columns:
        df["date"] = pd.to_datetime(df["date"])
    return df


@st.cache_data(ttl=3600)
def load_fan_chart_data() -> pd.DataFrame:
    return _safe_csv(MODULE5_DIR / "fan_chart_data.csv")


@st.cache_data(ttl=3600)
def load_var_table() -> pd.DataFrame:
    return _safe_csv(MODULE5_DIR / "var_table.csv")


@st.cache_data(ttl=3600)
def load_cvar_table() -> pd.DataFrame:
    return _safe_csv(MODULE5_DIR / "cvar_table.csv")


@st.cache_data(ttl=3600)
def load_confidence_intervals() -> pd.DataFrame:
    return _safe_csv(MODULE5_DIR / "confidence_intervals.csv")


@st.cache_data(ttl=3600)
def load_event_probabilities() -> pd.DataFrame:
    return _safe_csv(MODULE5_DIR / "event_probabilities.csv")


@st.cache_data(ttl=3600)
def load_stress_test_results() -> pd.DataFrame:
    return _safe_csv(MODULE5_DIR / "stress_test_results.csv")


@st.cache_data(ttl=3600)
def load_simulation_summary() -> dict | None:
    path = MODULE5_DIR / "simulation_summary.joblib"
    if not path.exists():
        return None
    try:
        return joblib.load(path)
    except Exception:
        return None


@st.cache_data(ttl=3600)
def load_risk_report_summary() -> str:
    path = MODULE5_DIR / "risk_report_summary.txt"
    return path.read_text(encoding="utf-8") if path.exists() else ""


@st.cache_data(ttl=3600)
def load_training_summary() -> dict:
    path = MODULE3_DIR / "training_summary.joblib"
    if not path.exists():
        return {}
    try:
        return joblib.load(path)
    except Exception:
        return {}


@st.cache_data(ttl=3600)
def load_predictions_from_db() -> pd.DataFrame:
    conn = get_db_connection()
    try:
        df = pd.read_sql_query(
            """
            SELECT prediction_date, target_date, model_name, predicted_price,
                   predicted_direction, confidence_interval_low, confidence_interval_high,
                   actual_price, prediction_error, created_at
            FROM predictions
            ORDER BY prediction_date, target_date, model_name
            """,
            conn,
        )
        for c in ["prediction_date", "target_date", "created_at"]:
            if c in df.columns:
                df[c] = pd.to_datetime(df[c])
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_actual_prices_from_db() -> pd.DataFrame:
    conn = get_db_connection()
    try:
        df = pd.read_sql_query(
            """
            SELECT date, wti_close, wti_open, wti_high, wti_low, wti_volume,
                   brent_close, usd_index, treasury_10y
            FROM daily_prices
            ORDER BY date
            """,
            conn,
        )
        if "date" in df.columns:
            df["date"] = pd.to_datetime(df["date"])
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_model_performance_from_db() -> pd.DataFrame:
    conn = get_db_connection()
    try:
        df = pd.read_sql_query(
            """
            SELECT evaluation_date, model_name, rolling_rmse_30d, rolling_mae_30d, directional_accuracy_30d
            FROM model_performance
            ORDER BY evaluation_date, model_name
            """,
            conn,
        )
        if "evaluation_date" in df.columns:
            df["evaluation_date"] = pd.to_datetime(df["evaluation_date"])
        return df
    except Exception:
        return pd.DataFrame()


@st.cache_data(ttl=3600)
def load_features_dataset() -> pd.DataFrame:
    if not FEATURES_DATASET_PATH.exists():
        return pd.DataFrame()
    try:
        df = joblib.load(FEATURES_DATASET_PATH)
        if isinstance(df.index, pd.DatetimeIndex):
            return df.reset_index().rename(columns={df.index.name or "index": "date"})
        return df.copy()
    except Exception:
        return pd.DataFrame()


def get_latest_price() -> tuple[float | None, pd.Timestamp | None]:
    prices = load_actual_prices_from_db()
    if prices.empty:
        return None, None
    latest = prices.sort_values("date").iloc[-1]
    return float(latest["wti_close"]), pd.Timestamp(latest["date"])


def get_latest_prediction(model_name: str = "ensemble") -> pd.Series | None:
    preds = load_predictions_from_db()
    if preds.empty:
        return None
    model_preds = preds[preds["model_name"].str.contains(model_name, case=False, na=False)]
    if model_preds.empty:
        return preds.sort_values("prediction_date").iloc[-1]
    return model_preds.sort_values("prediction_date").iloc[-1]