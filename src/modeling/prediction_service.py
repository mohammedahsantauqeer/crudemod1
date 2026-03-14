from __future__ import annotations

import joblib
import pandas as pd
import torch

from src.database.data_access import (
    get_latest_actual_price,
    get_pending_predictions,
    get_predictions,
    insert_model_performance,
    insert_prediction,
    update_actual_price,
)
from src.feature_engineering.feature_pipeline import FEATURES_ARTIFACT_PATH, build_and_save_features
from src.modeling.artifacts import MODELS_PATH, TRAINING_SUMMARY_PATH
from src.modeling.evaluator import compute_rolling_metrics
from src.modeling.garch_model import fit_garch, generate_volatility_features
from src.modeling.lstm_model import LSTMForecaster
from src.utils.logger import get_logger


logger = get_logger("module3_prediction_service")


def _load_models_bundle() -> dict[str, object]:
    if not MODELS_PATH.exists():
        raise FileNotFoundError("Module 3 models not found. Train Module 3 first.")
    return joblib.load(MODELS_PATH)


def _load_features() -> pd.DataFrame:
    if FEATURES_ARTIFACT_PATH.exists():
        return joblib.load(FEATURES_ARTIFACT_PATH)
    return build_and_save_features().df


def _prediction_interval(predicted_return: float, residual_scale: float = 0.02) -> tuple[float, float]:
    return predicted_return - residual_scale, predicted_return + residual_scale


def generate_next_day_prediction() -> dict[str, object]:
    bundle = _load_models_bundle()
    feature_df = _load_features()
    latest = feature_df[feature_df["target_return_1d"].isna()].tail(1).copy()
    if latest.empty:
        raise ValueError("No latest unlabeled feature row available for prediction")

    returns = feature_df["wti_return_1d"].dropna()
    latest["garch_volatility"] = float(
        generate_volatility_features(returns, fit_garch(returns, "2020-12-31"), "2020-12-31").reindex(feature_df.index).ffill().iloc[-1]
    )

    feature_columns = bundle["feature_columns"]
    X_live = latest[feature_columns].copy()
    xgb_pred = float(bundle["xgb_regressor"].predict(X_live)[0])

    scaler = bundle["lstm_scaler"]
    lstm_config = bundle["lstm_config"]
    lstm_feature_columns = bundle.get("lstm_feature_columns", feature_columns)
    history = feature_df[feature_df["target_return_1d"].notna()].copy()
    returns_hist = history["wti_return_1d"].dropna()
    history["garch_volatility"] = generate_volatility_features(returns_hist, fit_garch(returns_hist, "2020-12-31"), "2020-12-31").reindex(history.index).ffill().bfill()
    history_plus_live = pd.concat([history.tail(lstm_config["window_size"]), latest])
    seq_features = history_plus_live[lstm_feature_columns]
    seq_scaled = scaler.transform(seq_features)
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

    w1, w2 = tuple(bundle.get("ensemble_weights", (0.5, 0.5)))
    predicted_return = float((w1 * xgb_pred) + (w2 * lstm_pred))

    latest_date = pd.Timestamp(latest.index[0])
    latest_price = float(latest["wti_close"].iloc[0])
    target_date = (latest_date + pd.offsets.BDay(1)).date().isoformat()
    prediction_date = latest_date.date().isoformat()
    predicted_price = latest_price * (1.0 + predicted_return)
    direction = "up" if predicted_return >= 0 else "down"
    ci_low_return, ci_high_return = _prediction_interval(predicted_return)
    ci_low_price = latest_price * (1.0 + ci_low_return)
    ci_high_price = latest_price * (1.0 + ci_high_return)

    insert_prediction(
        prediction_date=prediction_date,
        target_date=target_date,
        model_name="ensemble",
        predicted_price=predicted_price,
        predicted_direction=direction,
        ci_low=ci_low_price,
        ci_high=ci_high_price,
    )

    return {
        "prediction_date": prediction_date,
        "target_date": target_date,
        "model_name": "ensemble",
        "predicted_return": predicted_return,
        "predicted_price": predicted_price,
        "predicted_direction": direction,
    }


def reconcile_pending_predictions() -> int:
    pending = get_pending_predictions()
    latest_actual_date, latest_actual_price = get_latest_actual_price()
    if pending.empty or latest_actual_date is None or latest_actual_price is None:
        return 0
    updates = 0
    latest_actual_date_ts = pd.Timestamp(latest_actual_date)
    for row in pending.itertuples(index=False):
        if pd.Timestamp(row.target_date) <= latest_actual_date_ts:
            update_actual_price(pd.Timestamp(row.target_date).date().isoformat(), row.model_name, float(latest_actual_price))
            updates += 1
    return updates


def refresh_model_performance_from_predictions(window: int = 30) -> pd.DataFrame:
    _ = joblib.load(TRAINING_SUMMARY_PATH) if TRAINING_SUMMARY_PATH.exists() else {}
    reconcile_pending_predictions()
    predictions = get_predictions(model_name="ensemble")
    completed = predictions.dropna(subset=["actual_price", "predicted_price"]).copy()
    if completed.empty:
        return pd.DataFrame(columns=["evaluation_date", "model_name", "rolling_rmse_30d", "rolling_mae_30d", "directional_accuracy_30d"])
    rolling = compute_rolling_metrics(completed["target_date"], completed["actual_price"], completed["predicted_price"], "ensemble", window=window)
    for row in rolling.itertuples(index=False):
        insert_model_performance(row.evaluation_date, row.model_name, row.rolling_rmse_30d, row.rolling_mae_30d, row.directional_accuracy_30d)
    return rolling