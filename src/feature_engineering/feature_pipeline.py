from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import pandas as pd

from src.data_preprocessing.data_cleaner import clean_data
from src.data_preprocessing.data_loader import load_data
from src.data_preprocessing.frequency_aligner import align_frequencies
from src.feature_engineering.calendar_features import add_calendar_features
from src.feature_engineering.lag_features import add_lag_features
from src.feature_engineering.macro_features import add_macro_features
from src.feature_engineering.price_features import add_price_features
from src.feature_engineering.supply_chain_features import add_supply_chain_features
from src.feature_engineering.target_builder import add_targets
from src.utils.logger import get_logger


logger = get_logger("feature_pipeline")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
FEATURES_ARTIFACT_PATH = PROJECT_ROOT / "data" / "features_dataset.joblib"
FEATURES_METADATA_PATH = PROJECT_ROOT / "data" / "features_metadata.joblib"


@dataclass
class FeatureBuildResult:
    df: pd.DataFrame
    summary: dict[str, object]


def _build_summary(df: pd.DataFrame) -> dict[str, object]:
    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "start_date": str(df.index.min().date()) if not df.empty else None,
        "end_date": str(df.index.max().date()) if not df.empty else None,
        "total_nulls": int(df.isnull().sum().sum()),
        "target_return_nulls": int(df["target_return_1d"].isnull().sum()) if "target_return_1d" in df.columns else 0,
        "target_direction_nulls": int(df["target_direction_1d"].isnull().sum()) if "target_direction_1d" in df.columns else 0,
    }


def build_features() -> pd.DataFrame:
    daily, weekly, monthly = load_data()
    df = align_frequencies(daily, weekly, monthly)
    df = clean_data(df)
    df = add_price_features(df)
    df = add_supply_chain_features(df)
    df = add_macro_features(df)
    df = add_calendar_features(df)
    df = add_lag_features(df)
    df = add_targets(df)
    df = df.iloc[252:].copy()
    summary = _build_summary(df)
    logger.info(
        "Final dataset: %s rows, %s columns; range=%s to %s; total_nulls=%s; target_nulls=%s",
        summary["rows"],
        summary["columns"],
        summary["start_date"],
        summary["end_date"],
        summary["total_nulls"],
        summary["target_return_nulls"],
    )
    return df


def build_and_save_features() -> FeatureBuildResult:
    df = build_features()
    summary = _build_summary(df)
    FEATURES_ARTIFACT_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(df, FEATURES_ARTIFACT_PATH)
    joblib.dump(summary, FEATURES_METADATA_PATH)
    logger.info("Saved feature dataset to %s and metadata to %s", FEATURES_ARTIFACT_PATH, FEATURES_METADATA_PATH)
    return FeatureBuildResult(df=df, summary=summary)
