from __future__ import annotations

import joblib
import pandas as pd

from src.data_preprocessing.splitter import SplitResult, split_data
from src.feature_engineering.feature_pipeline import FEATURES_ARTIFACT_PATH, build_and_save_features


def load_or_build_feature_frame() -> pd.DataFrame:
    if FEATURES_ARTIFACT_PATH.exists():
        return joblib.load(FEATURES_ARTIFACT_PATH)
    return build_and_save_features().df


def load_split_result() -> SplitResult:
    df = load_or_build_feature_frame()
    return split_data(df)