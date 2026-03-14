from __future__ import annotations

import numpy as np
import pandas as pd


def _rsi(series: pd.Series, window: int = 14) -> pd.Series:
    delta = series.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_gain = gains.rolling(window).mean()
    avg_loss = losses.rolling(window).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    rsi = 100 - (100 / (1 + rs))
    rsi = rsi.where(avg_loss != 0, 100)
    rsi = rsi.where(avg_gain != 0, 0)
    return rsi.clip(0, 100)


def add_price_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["wti_return_1d"] = data["wti_close"].pct_change(1)
    data["wti_return_5d"] = data["wti_close"].pct_change(5)
    data["wti_return_21d"] = data["wti_close"].pct_change(21)
    data["wti_volatility_10d"] = data["wti_return_1d"].rolling(10).std()
    data["wti_volatility_30d"] = data["wti_return_1d"].rolling(30).std()
    data["wti_ma_5"] = data["wti_close"].rolling(5).mean()
    data["wti_ma_21"] = data["wti_close"].rolling(21).mean()
    data["wti_ma_63"] = data["wti_close"].rolling(63).mean()
    data["wti_ma_cross_5_21"] = data["wti_ma_5"] - data["wti_ma_21"]
    data["wti_ma_cross_21_63"] = data["wti_ma_21"] - data["wti_ma_63"]
    data["wti_daily_range"] = (data["wti_high"] - data["wti_low"]) / data["wti_close"]
    data["wti_overnight_gap"] = (data["wti_open"] - data["wti_close"].shift(1)) / data["wti_close"].shift(1)
    data["wti_volume_ma_ratio"] = data["wti_volume"] / data["wti_volume"].rolling(21).mean()
    data["wti_brent_spread"] = data["brent_close"] - data["wti_close"]
    data["wti_brent_spread_change"] = data["wti_brent_spread"].diff(1)
    data["wti_rsi_14"] = _rsi(data["wti_close"], 14)
    return data
