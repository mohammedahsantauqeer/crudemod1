from __future__ import annotations

import time
from datetime import UTC, datetime, timedelta
from typing import Callable

import pandas as pd
import yfinance as yf

from src.database.data_access import get_table_date_range, upsert_daily_prices
from src.utils.config_loader import load_config
from src.utils.logger import get_logger


logger = get_logger("price_fetcher")


def determine_fetch_range() -> tuple[str | None, str | None]:
    config = load_config()
    today = config["data_range"]["end_date"]
    _, max_date = get_table_date_range("daily_prices")
    if not max_date:
        earliest_start = min(
            pd.to_datetime(ticker_config["start_date"])
            for ticker_config in config["tickers"].values()
        ).strftime("%Y-%m-%d")
        return earliest_start, today
    next_date = (pd.to_datetime(max_date) + timedelta(days=1)).strftime("%Y-%m-%d")
    if next_date > today:
        return None, None
    return next_date, today


def _effective_start_date(last_loaded_date: str | None, configured_start_date: str) -> str:
    if not last_loaded_date:
        return configured_start_date
    return max(
        pd.to_datetime(last_loaded_date) + timedelta(days=1),
        pd.to_datetime(configured_start_date),
    ).strftime("%Y-%m-%d")


def _fetch_ticker_history(ticker: str, start_date: str, end_date: str) -> pd.DataFrame:
    return yf.download(ticker, start=start_date, end=(pd.to_datetime(end_date) + timedelta(days=1)).strftime("%Y-%m-%d"), progress=False, auto_adjust=False)


def _flatten_columns(df: pd.DataFrame) -> pd.DataFrame:
    flattened = df.copy()
    if isinstance(flattened.columns, pd.MultiIndex):
        flattened.columns = [column[0] if isinstance(column, tuple) else column for column in flattened.columns]
    return flattened


def _prepare_ticker_frame(df: pd.DataFrame, ticker_name: str) -> pd.DataFrame:
    if df.empty:
        return pd.DataFrame()
    prepared = _flatten_columns(df).reset_index().rename(columns={"Date": "date", "index": "date"})
    prepared["date"] = pd.to_datetime(prepared["date"]).dt.strftime("%Y-%m-%d")

    if ticker_name == "wti":
        return prepared[["date", "Open", "High", "Low", "Close", "Volume"]].rename(
            columns={
                "Open": "wti_open",
                "High": "wti_high",
                "Low": "wti_low",
                "Close": "wti_close",
                "Volume": "wti_volume",
            }
        )
    mapping = {
        "brent": "brent_close",
        "usd_index": "usd_index",
        "treasury_10y": "treasury_10y",
    }
    return prepared[["date", "Close"]].rename(columns={"Close": mapping[ticker_name]})


def fetch_prices(download_func: Callable[..., pd.DataFrame] | None = None) -> pd.DataFrame:
    fetch_range = determine_fetch_range()
    if fetch_range == (None, None):
        logger.info("daily_prices already up to date")
        return pd.DataFrame()

    _, end_date = fetch_range
    config = load_config()
    retry_config = config["retry"]
    download = download_func or _fetch_ticker_history
    merged: pd.DataFrame | None = None
    successful_tickers = 0
    _, max_date = get_table_date_range("daily_prices")

    for ticker_name, ticker_config in config["tickers"].items():
        ticker_symbol = ticker_config["symbol"]
        start_date = _effective_start_date(max_date, ticker_config["start_date"])
        if start_date > end_date:
            logger.info("%s already up to date for configured availability window", ticker_name)
            continue
        last_error: Exception | None = None
        ticker_frame = pd.DataFrame()
        for attempt in range(1, retry_config["max_attempts"] + 1):
            try:
                ticker_frame = download(ticker_symbol, start_date, end_date)
                if ticker_frame.empty:
                    logger.warning("Empty response for %s (%s)", ticker_name, ticker_symbol)
                break
            except Exception as exc:  # pragma: no cover - exercised via tests with fake download
                last_error = exc
                logger.warning(
                    "Attempt %s failed for %s (%s): %s",
                    attempt,
                    ticker_name,
                    ticker_symbol,
                    exc,
                )
                if attempt < retry_config["max_attempts"]:
                    time.sleep(retry_config["delay_seconds"])
        if ticker_frame.empty:
            if last_error is not None:
                logger.error("Failed to fetch %s after retries", ticker_name)
            continue

        prepared = _prepare_ticker_frame(ticker_frame, ticker_name)
        merged = prepared if merged is None else merged.merge(prepared, on="date", how="outer")
        successful_tickers += 1

    if merged is None or merged.empty or successful_tickers == 0:
        logger.error("No ticker data fetched successfully; nothing written to database")
        return pd.DataFrame()

    merged = merged.sort_values("date").reset_index(drop=True)
    upsert_daily_prices(merged)
    logger.info(
        "Fetched %s new daily price rows from %s to %s",
        len(merged),
        merged["date"].min(),
        merged["date"].max(),
    )
    return merged


if __name__ == "__main__":
    fetch_prices()
