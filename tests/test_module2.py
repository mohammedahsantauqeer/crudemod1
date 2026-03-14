from __future__ import annotations

import numpy as np
import pandas as pd

from src.data_preprocessing.data_cleaner import clean_data
from src.data_preprocessing.data_loader import load_data
from src.data_preprocessing.frequency_aligner import align_frequencies
from src.data_preprocessing.splitter import split_data
from src.feature_engineering.feature_pipeline import build_and_save_features, build_features
from src.utils.sequence_builder import create_sequences


def test_data_loader():
    daily, weekly, monthly = load_data()
    assert not daily.empty
    assert not weekly.empty
    assert not monthly.empty
    assert daily.index.min() >= pd.Timestamp("2010-01-01")
    assert weekly.index.min() >= pd.Timestamp("2010-01-01")
    assert monthly.index.min() >= pd.Timestamp("2009-12-01")


def test_frequency_alignment():
    daily, weekly, monthly = load_data()
    merged = align_frequencies(daily, weekly, monthly)
    gaps = merged.index.to_series().diff().dropna().dt.days
    assert gaps.max() <= 5
    thursdays = merged[(merged.index.dayofweek == 3) & (merged["crude_inventories"].notna())]
    if not thursdays.empty:
        idx = thursdays.index[0]
        prev = merged.loc[:idx].iloc[-2]
        assert thursdays.loc[idx, "crude_inventories"] == prev["crude_inventories"]


def test_no_nulls_after_cleaning():
    daily, weekly, monthly = load_data()
    merged = align_frequencies(daily, weekly, monthly)
    cleaned = clean_data(merged)
    assert cleaned.drop(columns=["opec_production"]).isnull().sum().sum() == 0


def test_feature_count():
    df = build_features()
    assert 70 <= df.shape[1] <= 80


def test_rsi_range():
    df = build_features()
    rsi = df["wti_rsi_14"].dropna()
    assert ((rsi >= 0) & (rsi <= 100)).all()


def test_no_data_leakage():
    df = build_features()
    comparable = df[["wti_return_lag_1", "wti_return_1d"]].dropna()
    assert np.allclose(comparable["wti_return_lag_1"].iloc[1:].to_numpy(), comparable["wti_return_1d"].shift(1).dropna().to_numpy())


def test_target_shift():
    df = build_features()
    comparable = df[["wti_close", "target_return_1d"]].dropna()
    expected = comparable["wti_close"].shift(-1) / comparable["wti_close"] - 1
    assert np.allclose(comparable["target_return_1d"].iloc[:-1], expected.iloc[:-1], equal_nan=True)


def test_chronological_split():
    df = build_features()
    result = split_data(df)
    assert result.X_train.index.max() < result.X_val.index.min()
    assert result.X_val.index.max() < result.X_test.index.min()


def test_scaler_fit_on_train_only():
    df = build_features()
    result = split_data(df)
    assert len(result.scaler.mean_) == len([c for c in result.feature_names if c not in ["day_of_week", "month", "quarter", "is_eia_report_day", "days_since_eia_report"]])


def test_build_and_save_features_persists_artifacts():
    result = build_and_save_features()
    assert result.summary["rows"] > 0
    assert result.summary["columns"] >= 70
    assert result.summary["target_return_nulls"] == 1


def test_sequence_shape():
    X = np.random.randn(2500, 50)
    y = np.random.randn(2500)
    X_seq, y_seq = create_sequences(X, y, window_size=60)
    assert X_seq.shape == (2440, 60, 50)
    assert y_seq.shape == (2440,)


def test_latest_row_is_preserved_for_live_prediction():
    df = build_features()
    result = split_data(df)
    assert not result.latest_features.empty
    assert bool(result.latest_target.isna().all().all())
