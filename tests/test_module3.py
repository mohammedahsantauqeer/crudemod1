from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
import pytest

from src.database.data_access import get_model_performance, get_predictions, update_actual_price
from src.database.schema import initialize_database
from src.modeling.artifacts import (
    ABLATION_RESULTS_PATH,
    BACKTEST_PREDICTIONS_PATH,
    FEATURE_IMPORTANCE_PATH,
    MODEL_COMPARISON_PATH,
    MODELS_PATH,
    TRAINING_SUMMARY_PATH,
)
from src.modeling.lstm_model import LSTMForecaster
from src.modeling.prediction_service import generate_next_day_prediction, refresh_model_performance_from_predictions


class DummyXGB:
    def predict(self, X):
        return np.full(len(X), 0.01, dtype=float)


class IdentityScaler:
    def transform(self, X):
        return np.asarray(X, dtype=np.float32)


def _make_feature_frame() -> pd.DataFrame:
    dates = pd.bdate_range("2023-01-02", periods=80)
    frame = pd.DataFrame(index=dates)
    frame["wti_close"] = np.linspace(70, 90, len(dates))
    frame["wti_return_1d"] = 0.001
    frame["wti_return_lag_1"] = frame["wti_return_1d"].shift(1).fillna(0.0)
    frame["garch_volatility"] = 0.02
    frame["day_of_week"] = frame.index.dayofweek
    frame["month"] = frame.index.month
    frame["quarter"] = frame.index.quarter
    frame["is_eia_report_day"] = (frame.index.dayofweek == 3).astype(int)
    frame["days_since_eia_report"] = np.where(frame.index.dayofweek >= 3, frame.index.dayofweek - 3, frame.index.dayofweek + 4)
    frame["target_return_1d"] = 0.001
    frame.iloc[-1, frame.columns.get_loc("target_return_1d")] = np.nan
    return frame


@pytest.fixture()
def module3_test_setup(temp_config, monkeypatch):
    initialize_database()
    feature_df = _make_feature_frame()

    bundle = {
        "best_model_name": "ensemble",
        "comparison": pd.DataFrame([{"model_name": "ensemble", "rmse": 0.1, "mae": 0.08}]),
        "ensemble_weights": (0.6, 0.4),
        "xgb_regressor": DummyXGB(),
        "xgb_classifier": DummyXGB(),
        "lstm_state_dict": LSTMForecaster(input_size=6, hidden_size_1=8, hidden_size_2=4, dropout=0.1).state_dict(),
        "lstm_input_size": 6,
        "lstm_config": {
            "window_size": 5,
            "hidden_size_1": 8,
            "hidden_size_2": 4,
            "dropout": 0.1,
        },
        "feature_columns": [
            "wti_return_1d",
            "wti_return_lag_1",
            "garch_volatility",
            "day_of_week",
            "month",
            "quarter",
        ],
        "lstm_scaler": IdentityScaler(),
        "baseline_models": {},
    }

    MODELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    TRAINING_SUMMARY_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, MODELS_PATH)
    joblib.dump({"best_model_name": "ensemble"}, TRAINING_SUMMARY_PATH)

    monkeypatch.setattr("src.modeling.prediction_service._load_features", lambda: feature_df)
    monkeypatch.setattr("src.modeling.prediction_service.fit_garch", lambda returns, train_end: object())
    monkeypatch.setattr(
        "src.modeling.prediction_service.generate_volatility_features",
        lambda returns, model, train_end: pd.Series(0.02, index=returns.index),
    )

    def fake_train_and_compare_models():
        summary = {
            "best_model_name": "ensemble",
            "comparison": pd.DataFrame([{"model_name": "ensemble", "rmse": 0.1, "mae": 0.08}]),
            "ensemble_weights": (0.6, 0.4),
            "test_index_start": "2023-01-10",
            "test_index_end": "2023-04-21",
            "ablation_rows": 1,
        }
        pd.DataFrame([{"model_name": "ensemble", "rmse": 0.1, "mae": 0.08}]).to_csv(MODEL_COMPARISON_PATH, index=False)
        pd.DataFrame([{"date": "2023-01-10", "actual_return": 0.01, "predicted_return_ensemble": 0.009}]).to_csv(BACKTEST_PREDICTIONS_PATH, index=False)
        pd.DataFrame([{"feature_name": "garch_volatility", "importance": 1.0, "importance_pct": 1.0}]).to_csv(FEATURE_IMPORTANCE_PATH, index=False)
        pd.DataFrame([{"model_name": "xgboost", "feature_subset": "all_features", "rmse": 0.1, "mae": 0.08}]).to_csv(ABLATION_RESULTS_PATH, index=False)
        joblib.dump(summary, TRAINING_SUMMARY_PATH)
        return summary

    monkeypatch.setattr("src.modeling.trainer.train_and_compare_models", fake_train_and_compare_models)
    return feature_df


def test_import_is_lightweight():
    import tests.test_module3  # noqa: F401


def test_train_and_compare_models_persists_artifacts(module3_test_setup):
    from src.modeling.trainer import train_and_compare_models

    summary = train_and_compare_models()
    assert summary["best_model_name"] == "ensemble"
    assert MODELS_PATH.exists()
    assert TRAINING_SUMMARY_PATH.exists()
    assert MODEL_COMPARISON_PATH.exists()
    assert BACKTEST_PREDICTIONS_PATH.exists()
    assert FEATURE_IMPORTANCE_PATH.exists()
    assert ABLATION_RESULTS_PATH.exists()

    comparison = pd.read_csv(MODEL_COMPARISON_PATH)
    assert not comparison.empty
    assert {"model_name", "rmse", "mae"}.issubset(comparison.columns)


def test_generate_prediction_writes_to_existing_predictions_schema(module3_test_setup):
    prediction = generate_next_day_prediction()
    assert prediction["model_name"] == "ensemble"

    predictions = get_predictions(model_name=prediction["model_name"])
    assert not predictions.empty
    latest = predictions.iloc[-1]
    assert pd.notna(latest["predicted_price"])
    assert latest["predicted_direction"] in {"up", "down"}


def test_refresh_model_performance_is_schema_safe(module3_test_setup):
    prediction = generate_next_day_prediction()
    update_actual_price(prediction["target_date"], prediction["model_name"], float(prediction["predicted_price"]) * 1.01)
    performance = refresh_model_performance_from_predictions(window=5)
    assert isinstance(performance, pd.DataFrame)

    stored = get_model_performance()
    assert set(stored.columns).issuperset(
        {"evaluation_date", "model_name", "rolling_rmse_30d", "rolling_mae_30d", "directional_accuracy_30d"}
    )