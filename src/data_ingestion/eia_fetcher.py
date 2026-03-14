from __future__ import annotations

import time
from datetime import timedelta
from typing import Any, Callable

import pandas as pd
import requests

from src.database.data_access import get_table_date_range, upsert_weekly_eia
from src.utils.config_loader import load_config
from src.utils.logger import get_logger


logger = get_logger("eia_fetcher")
SERIES_COLUMN_MAP = {
    "WCESTUS1": "crude_inventories",
    "WCRSTUS1": "cushing_inventories",
    "WCRFPUS2": "production",
    "WPULEUS3": "refinery_utilization",
    "WCRIMUS2": "crude_imports",
    "WCREXUS2": "crude_exports",
    "WGTSTUS1": "gasoline_inventories",
    "WDISTUS1": "distillate_inventories",
}


def determine_fetch_range() -> tuple[str | None, str | None]:
    config = load_config()
    today = config["data_range"]["end_date"]
    _, max_date = get_table_date_range("weekly_eia")
    if not max_date:
        earliest_start = min(
            pd.to_datetime(series_config["start_date"])
            for series_config in config["eia_series"].values()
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


def _build_eia_url(api_key: str, route: str, series_id: str, start_date: str, end_date: str) -> tuple[str, dict[str, Any]]:
    url = f"https://api.eia.gov/v2/{route}"
    params: dict[str, Any] = {
        "api_key": api_key,
        "frequency": "weekly",
        "data[0]": "value",
        "facets[series][]": series_id,
        "start": start_date,
        "end": end_date,
        "sort[0][column]": "period",
        "sort[0][direction]": "asc",
    }
    return url, params


def _validate_series(column_name: str, df: pd.DataFrame) -> pd.DataFrame:
    if df.empty:
        return df
    if column_name == "refinery_utilization":
        return df[df[column_name].between(0, 100, inclusive="both") | df[column_name].isna()]
    if column_name.endswith("inventories") or column_name in {"production", "crude_imports", "crude_exports"}:
        return df[(df[column_name] >= 0) | df[column_name].isna()]
    return df


def _fetch_series(
    session_get: Callable[..., Any],
    api_key: str,
    route: str,
    series_id: str,
    start_date: str,
    end_date: str,
) -> pd.DataFrame:
    url, params = _build_eia_url(api_key, route, series_id, start_date, end_date)
    response = session_get(url, params=params, timeout=30)
    response.raise_for_status()
    payload = response.json()
    data = payload.get("response", {}).get("data", [])
    if not data:
        return pd.DataFrame()
    column_name = SERIES_COLUMN_MAP[series_id]
    frame = pd.DataFrame(data)
    frame = frame.rename(columns={"period": "report_date", "value": column_name})
    frame = frame[["report_date", column_name]]
    frame["report_date"] = pd.to_datetime(frame["report_date"]).dt.strftime("%Y-%m-%d")
    frame[column_name] = pd.to_numeric(frame[column_name], errors="coerce")
    return _validate_series(column_name, frame)


def fetch_eia_data(session_get: Callable[..., Any] | None = None) -> pd.DataFrame:
    fetch_range = determine_fetch_range()
    if fetch_range == (None, None):
        logger.info("weekly_eia already up to date")
        return pd.DataFrame()

    _, end_date = fetch_range
    config = load_config()
    api_key = config["api_keys"].get("eia")
    if not api_key or api_key == "${EIA_API_KEY}":
        logger.error("EIA API key is not configured")
        return pd.DataFrame()

    request_get = session_get or requests.get
    retry_config = config["retry"]
    merged: pd.DataFrame | None = None

    _, max_date = get_table_date_range("weekly_eia")
    fetched_columns: list[str] = []

    for column_name, series_config in config["eia_series"].items():
        series_id = series_config["id"]
        route = series_config["route"]
        start_date = _effective_start_date(max_date, series_config["start_date"])
        if start_date > end_date:
            logger.info("%s already up to date for configured availability window", column_name)
            continue

        series_frame = pd.DataFrame()
        for attempt in range(1, retry_config["max_attempts"] + 1):
            try:
                series_frame = _fetch_series(request_get, api_key, route, series_id, start_date, end_date)
                if series_frame.empty:
                    logger.warning("Empty EIA response for %s via %s", series_id, route)
                break
            except Exception as exc:  # pragma: no cover
                logger.warning("Attempt %s failed for EIA series %s via %s: %s", attempt, series_id, route, exc)
                if attempt < retry_config["max_attempts"]:
                    time.sleep(retry_config["delay_seconds"])
        if series_frame.empty:
            continue
        merged = series_frame if merged is None else merged.merge(series_frame, on="report_date", how="outer")
        fetched_columns.append(column_name)

    if merged is None or merged.empty:
        logger.error("No EIA series fetched successfully; nothing written to database")
        return pd.DataFrame()

    merged = merged.sort_values("report_date").reset_index(drop=True)
    upsert_weekly_eia(merged)
    logger.info(
        "Fetched %s weekly EIA rows from %s to %s across %s series",
        len(merged),
        merged["report_date"].min(),
        merged["report_date"].max(),
        len(fetched_columns),
    )
    return merged


if __name__ == "__main__":
    fetch_eia_data()
