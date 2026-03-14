from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils.logger import get_logger


logger = get_logger("splitter")
PROJECT_ROOT = Path(__file__).resolve().parents[2]
SCALER_PATH = PROJECT_ROOT / "data" / "feature_scaler.joblib"
TARGET_COLUMNS = ["target_return_1d", "target_direction_1d"]
RAW_COLUMNS = [
    "wti_close",
    "wti_open",
    "wti_high",
    "wti_low",
    "wti_volume",
    "brent_close",
    "usd_index",
    "treasury_10y",
    "crude_inventories",
    "cushing_inventories",
    "production",
    "refinery_utilization",
    "crude_imports",
    "crude_exports",
    "gasoline_inventories",
    "distillate_inventories",
    "fed_funds_rate",
    "cpi",
    "industrial_production",
    "opec_production",
]
CALENDAR_COLUMNS = ["day_of_week", "month", "quarter", "is_eia_report_day", "days_since_eia_report"]


@dataclass
class SplitResult:
    X_train: pd.DataFrame
    y_train: pd.Series
    X_val: pd.DataFrame
    y_val: pd.Series
    X_test: pd.DataFrame
    y_test: pd.Series
    scaler: StandardScaler
    feature_names: list[str]
    latest_row: pd.Series
    latest_features: pd.DataFrame
    latest_target: pd.Series


def split_data(df: pd.DataFrame) -> SplitResult:
    latest_row = df[df["target_return_1d"].isna()].tail(1)
    modeling_df = df[df["target_return_1d"].notna()].copy()

    train = modeling_df.loc[(modeling_df.index >= "2011-01-01") & (modeling_df.index <= "2020-12-31")]
    val = modeling_df.loc[(modeling_df.index >= "2021-01-01") & (modeling_df.index <= "2022-12-31")]
    test = modeling_df.loc[modeling_df.index >= "2023-01-01"]

    feature_columns = [column for column in modeling_df.columns if column not in TARGET_COLUMNS + RAW_COLUMNS]
    X_train = train[feature_columns].copy()
    X_val = val[feature_columns].copy()
    X_test = test[feature_columns].copy()
    y_train = train["target_return_1d"].copy()
    y_val = val["target_return_1d"].copy()
    y_test = test["target_return_1d"].copy()

    scale_columns = [column for column in feature_columns if column not in CALENDAR_COLUMNS]
    scaler = StandardScaler()
    X_train.loc[:, scale_columns] = scaler.fit_transform(X_train[scale_columns])
    X_val.loc[:, scale_columns] = scaler.transform(X_val[scale_columns])
    X_test.loc[:, scale_columns] = scaler.transform(X_test[scale_columns])

    latest_features = pd.DataFrame(columns=feature_columns)
    latest_target = pd.Series(dtype=float)
    if not latest_row.empty:
        latest_features = latest_row[feature_columns].copy()
        latest_features.loc[:, scale_columns] = scaler.transform(latest_features[scale_columns])
        latest_target = latest_row[TARGET_COLUMNS].copy()

    if X_train.empty or X_val.empty or X_test.empty:
        raise ValueError("Chronological split produced an empty split; verify feature dataset coverage")

    if not (X_train.index.max() < X_val.index.min() < X_test.index.min()):
        raise ValueError("Chronological split boundaries overlap or are out of order")

    SCALER_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, SCALER_PATH)

    logger.info(
        "Split data: train=%s, val=%s, test=%s",
        X_train.shape,
        X_val.shape,
        X_test.shape,
    )

    return SplitResult(
        X_train=X_train,
        y_train=y_train,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        scaler=scaler,
        feature_names=feature_columns,
        latest_row=latest_row.iloc[0] if not latest_row.empty else pd.Series(dtype=float),
        latest_features=latest_features,
        latest_target=latest_target,
    )
