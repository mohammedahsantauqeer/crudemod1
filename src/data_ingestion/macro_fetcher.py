from __future__ import annotations

import time
from datetime import timedelta
from pathlib import Path
from typing import Callable

import pandas as pd
from fredapi import Fred

from src.database.data_access import get_table_date_range, upsert_monthly_macro
from src.utils.config_loader import load_config
from src.utils.logger import get_logger


logger = get_logger("macro_fetcher")


def determine_fetch_range() -> tuple[str | None, str | None]:
    config = load_config()
    today = config["data_range"]["end_date"]
    _, max_date = get_table_date_range("monthly_macro")
    if not max_date:
        earliest_start = min(
            pd.to_datetime(series_config["start_date"])
            for series_config in config["fred_series"].values()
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


def _normalize_month_date(series: pd.Series) -> pd.Series:
    return pd.to_datetime(series).dt.to_period("M").dt.to_timestamp().dt.strftime("%Y-%m-%d")


def _load_opec_csv(csv_path: str | Path) -> pd.DataFrame:
    config = load_config()
    path = Path(csv_path)
    if not path.is_absolute():
        path = Path(config.get("_meta", {}).get("project_root", Path.cwd())) / path
    if not path.exists():
        return pd.DataFrame(columns=["month_date", "opec_production"])
    df = pd.read_csv(path)
    expected_columns = {"month_date", "opec_production"}
    if not expected_columns.issubset(df.columns):
        raise ValueError("OPEC CSV must contain month_date and opec_production columns")
    df = df[["month_date", "opec_production"]].copy()
    df["month_date"] = _normalize_month_date(df["month_date"])
    df["opec_production"] = pd.to_numeric(df["opec_production"], errors="coerce")
    return df


def fetch_macro_data(fred_factory: Callable[..., Fred] | None = None) -> pd.DataFrame:
    fetch_range = determine_fetch_range()
    if fetch_range == (None, None):
        logger.info("monthly_macro already up to date")
        return pd.DataFrame()

    _, end_date = fetch_range
    config = load_config()
    api_key = config["api_keys"].get("fred")
    if not api_key or api_key == "${FRED_API_KEY}":
        logger.error("FRED API key is not configured")
        return pd.DataFrame()

    fred_client = (fred_factory or Fred)(api_key=api_key)
    retry_config = config["retry"]
    merged: pd.DataFrame | None = None
    _, max_date = get_table_date_range("monthly_macro")

    for column_name, series_config in config["fred_series"].items():
        series_id = series_config["id"]
        start_date = _effective_start_date(max_date, series_config["start_date"])
        if start_date > end_date:
            logger.info("%s already up to date for configured availability window", column_name)
            continue
        fetched = pd.Series(dtype=float)
        for attempt in range(1, retry_config["max_attempts"] + 1):
            try:
                fetched = fred_client.get_series(series_id, observation_start=start_date, observation_end=end_date)
                break
            except Exception as exc:  # pragma: no cover
                logger.warning("Attempt %s failed for FRED series %s: %s", attempt, series_id, exc)
                if attempt < retry_config["max_attempts"]:
                    time.sleep(retry_config["delay_seconds"])
        if fetched.empty:
            logger.warning("Empty FRED response for %s", series_id)
            continue
        frame = fetched.reset_index()
        frame.columns = ["month_date", column_name]
        frame["month_date"] = _normalize_month_date(frame["month_date"])
        frame[column_name] = pd.to_numeric(frame[column_name], errors="coerce")
        merged = frame if merged is None else merged.merge(frame, on="month_date", how="outer")

    opec_frame = _load_opec_csv(config.get("opec", {}).get("csv_path", "data/opec_production.csv"))
    if merged is None:
        merged = opec_frame
    elif not opec_frame.empty:
        merged = merged.merge(opec_frame, on="month_date", how="outer")
    else:
        merged["opec_production"] = merged.get("opec_production")

    if merged is None or merged.empty:
        logger.error("No macro series fetched successfully; nothing written to database")
        return pd.DataFrame()

    if "opec_production" not in merged.columns:
        merged["opec_production"] = pd.NA

    merged = merged.sort_values("month_date").drop_duplicates(subset=["month_date"], keep="last").reset_index(drop=True)
    upsert_monthly_macro(merged)
    logger.info(
        "Fetched %s monthly macro rows from %s to %s",
        len(merged),
        merged["month_date"].min(),
        merged["month_date"].max(),
    )
    return merged


if __name__ == "__main__":
    fetch_macro_data()
