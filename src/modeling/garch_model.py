from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger("garch_model")

try:
    from arch import arch_model  # type: ignore
except ImportError:  # pragma: no cover
    arch_model = None


@dataclass
class GarchFallbackResult:
    conditional_volatility: pd.Series
    fitted: bool = False


def _ensure_series(returns_series: pd.Series) -> pd.Series:
    series = pd.Series(returns_series).dropna().astype(float)
    if not isinstance(series.index, pd.DatetimeIndex):
        series.index = pd.to_datetime(series.index)
    return series.sort_index()


def fit_garch(returns_series: pd.Series, train_end_date: str):
    series = _ensure_series(returns_series)
    train = series.loc[:train_end_date] * 100.0
    if arch_model is None:
        logger.warning("arch package not installed; using rolling-volatility fallback for GARCH features")
        volatility = train.rolling(20, min_periods=5).std().bfill() / 100.0
        return GarchFallbackResult(conditional_volatility=volatility, fitted=False)
    model = arch_model(train, mean="Constant", vol="GARCH", p=1, q=1, dist="t")
    return model.fit(disp="off")


def generate_volatility_features(returns_series: pd.Series, model_result, train_end_date: str) -> pd.Series:
    series = _ensure_series(returns_series)
    if getattr(model_result, "fitted", True) is False:
        return series.rolling(20, min_periods=5).std().bfill().clip(lower=1e-8).rename("garch_volatility")

    scaled = series * 100.0
    output = pd.Series(index=series.index, dtype=float, name="garch_volatility")
    train_mask = series.index <= pd.Timestamp(train_end_date)
    in_sample = pd.Series(model_result.conditional_volatility / 100.0, index=scaled.loc[train_mask].index)
    output.loc[in_sample.index] = in_sample.clip(lower=1e-8)
    current_result = model_result
    future_dates = series.index[~train_mask]
    for i, current_date in enumerate(future_dates):
        history = scaled.loc[: current_date - pd.Timedelta(days=1)]
        if i % 5 == 0 and arch_model is not None:
            current_result = arch_model(history, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        forecast = current_result.forecast(horizon=1, reindex=False)
        variance = float(forecast.variance.values[-1, 0])
        output.loc[current_date] = max((variance**0.5) / 100.0, 1e-8)
    return output.ffill().bfill().rename("garch_volatility")


def predict_returns_garch(returns_series: pd.Series, model_result, train_end_date: str) -> pd.Series:
    series = _ensure_series(returns_series)
    if getattr(model_result, "fitted", True) is False:
        return series.rolling(5, min_periods=1).mean().shift(1).fillna(0.0).rename("predicted_return_garch")

    scaled = series * 100.0
    preds = pd.Series(index=series.index, dtype=float, name="predicted_return_garch")
    current_result = model_result
    future_dates = series.index[series.index > pd.Timestamp(train_end_date)]
    for i, current_date in enumerate(future_dates):
        history = scaled.loc[: current_date - pd.Timedelta(days=1)]
        if i % 5 == 0 and arch_model is not None:
            current_result = arch_model(history, mean="Constant", vol="GARCH", p=1, q=1, dist="t").fit(disp="off")
        forecast = current_result.forecast(horizon=1, reindex=False)
        preds.loc[current_date] = float(forecast.mean.values[-1, 0]) / 100.0
    return preds.fillna(0.0)