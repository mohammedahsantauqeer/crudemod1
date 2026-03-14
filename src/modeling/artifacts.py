from __future__ import annotations

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[2]
MODULE3_DIR = PROJECT_ROOT / "data" / "module3"
PLOTS_DIR = MODULE3_DIR / "plots"
MODELS_PATH = MODULE3_DIR / "models.joblib"
TRAINING_SUMMARY_PATH = MODULE3_DIR / "training_summary.joblib"
BACKTEST_PREDICTIONS_PATH = MODULE3_DIR / "backtest_predictions.csv"
MODEL_COMPARISON_PATH = MODULE3_DIR / "model_comparison.csv"
ABLATION_RESULTS_PATH = MODULE3_DIR / "ablation_results.csv"
FEATURE_IMPORTANCE_PATH = MODULE3_DIR / "feature_importance.csv"
LSTM_HISTORY_PATH = MODULE3_DIR / "lstm_training_history.csv"
SELECTED_FEATURES_PATH = MODULE3_DIR / "selected_features.joblib"


def ensure_module3_dirs() -> None:
    MODULE3_DIR.mkdir(parents=True, exist_ok=True)
    PLOTS_DIR.mkdir(parents=True, exist_ok=True)