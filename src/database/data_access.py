from __future__ import annotations

from datetime import UTC, datetime
from typing import Iterable

import pandas as pd

from src.database.connection import get_connection


DATE_COLUMN_MAP = {
    "daily_prices": "date",
    "weekly_eia": "report_date",
    "monthly_macro": "month_date",
}

ALLOWED_RANGE_TABLES = set(DATE_COLUMN_MAP)


def _utc_now_str() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%d")


def _normalize_frame(df: pd.DataFrame, date_column: str) -> pd.DataFrame:
    normalized = df.copy()
    normalized[date_column] = pd.to_datetime(normalized[date_column]).dt.strftime("%Y-%m-%d")
    return normalized


def _upsert_dataframe(df: pd.DataFrame, table_name: str, columns: Iterable[str]) -> None:
    if df.empty:
        return

    ordered_columns = list(columns)
    aligned = df.reindex(columns=ordered_columns)
    records = aligned.where(pd.notnull(aligned), None).to_records(index=False).tolist()
    placeholders = ", ".join("?" for _ in ordered_columns)
    column_csv = ", ".join(ordered_columns)
    sql = f"INSERT OR REPLACE INTO {table_name} ({column_csv}) VALUES ({placeholders})"

    with get_connection() as connection:
        connection.executemany(sql, records)


def upsert_daily_prices(df: pd.DataFrame) -> None:
    columns = [
        "date",
        "wti_close",
        "wti_open",
        "wti_high",
        "wti_low",
        "wti_volume",
        "brent_close",
        "usd_index",
        "treasury_10y",
    ]
    _upsert_dataframe(_normalize_frame(df, "date"), "daily_prices", columns)


def upsert_weekly_eia(df: pd.DataFrame) -> None:
    columns = [
        "report_date",
        "crude_inventories",
        "cushing_inventories",
        "production",
        "refinery_utilization",
        "crude_imports",
        "crude_exports",
        "gasoline_inventories",
        "distillate_inventories",
    ]
    _upsert_dataframe(_normalize_frame(df, "report_date"), "weekly_eia", columns)


def upsert_monthly_macro(df: pd.DataFrame) -> None:
    columns = [
        "month_date",
        "fed_funds_rate",
        "cpi",
        "industrial_production",
        "opec_production",
    ]
    _upsert_dataframe(_normalize_frame(df, "month_date"), "monthly_macro", columns)


def insert_prediction(
    prediction_date: str,
    target_date: str,
    model_name: str,
    predicted_price: float | None,
    predicted_direction: str | None,
    ci_low: float | None,
    ci_high: float | None,
) -> None:
    sql = """
        INSERT OR REPLACE INTO predictions (
            prediction_date,
            target_date,
            model_name,
            predicted_price,
            predicted_direction,
            confidence_interval_low,
            confidence_interval_high,
            actual_price,
            prediction_error,
            created_at
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
    """
    with get_connection() as connection:
        connection.execute(
            sql,
            (
                prediction_date,
                target_date,
                model_name,
                predicted_price,
                predicted_direction,
                ci_low,
                ci_high,
                None,
                None,
                _utc_now_str(),
            ),
        )


def update_actual_price(target_date: str, model_name: str, actual_price: float) -> None:
    select_sql = "SELECT predicted_price FROM predictions WHERE target_date = ? AND model_name = ?"
    update_sql = """
        UPDATE predictions
        SET actual_price = ?, prediction_error = ?
        WHERE target_date = ? AND model_name = ?
    """
    with get_connection() as connection:
        row = connection.execute(select_sql, (target_date, model_name)).fetchone()
        if row is None:
            return
        predicted_price = row["predicted_price"]
        prediction_error = None if predicted_price is None else actual_price - predicted_price
        connection.execute(update_sql, (actual_price, prediction_error, target_date, model_name))


def insert_model_performance(
    evaluation_date: str,
    model_name: str,
    rmse: float | None,
    mae: float | None,
    directional_accuracy: float | None,
) -> None:
    sql = """
        INSERT OR REPLACE INTO model_performance (
            evaluation_date,
            model_name,
            rolling_rmse_30d,
            rolling_mae_30d,
            directional_accuracy_30d
        ) VALUES (?, ?, ?, ?, ?)
    """
    with get_connection() as connection:
        connection.execute(sql, (evaluation_date, model_name, rmse, mae, directional_accuracy))


def get_latest_actual_price() -> tuple[str | None, float | None]:
    sql = """
        SELECT date, wti_close
        FROM daily_prices
        WHERE wti_close IS NOT NULL
        ORDER BY date DESC
        LIMIT 1
    """
    with get_connection() as connection:
        row = connection.execute(sql).fetchone()
    if row is None:
        return None, None
    return row["date"], row["wti_close"]


def _read_query(sql: str, params: tuple = (), date_column: str | None = None) -> pd.DataFrame:
    with get_connection() as connection:
        df = pd.read_sql_query(sql, connection, params=params)
    if date_column and not df.empty:
        df[date_column] = pd.to_datetime(df[date_column])
    return df


def _build_date_filtered_query(table_name: str, start_date: str | None, end_date: str | None) -> tuple[str, tuple]:
    date_column = DATE_COLUMN_MAP[table_name]
    sql = f"SELECT * FROM {table_name}"
    params: list[str] = []
    clauses: list[str] = []
    if start_date:
        clauses.append(f"{date_column} >= ?")
        params.append(start_date)
    if end_date:
        clauses.append(f"{date_column} <= ?")
        params.append(end_date)
    if clauses:
        sql = f"{sql} WHERE {' AND '.join(clauses)}"
    sql = f"{sql} ORDER BY {date_column}"
    return sql, tuple(params)


def get_daily_prices(start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
    sql, params = _build_date_filtered_query("daily_prices", start_date, end_date)
    return _read_query(sql, params, "date")


def get_weekly_eia(start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
    sql, params = _build_date_filtered_query("weekly_eia", start_date, end_date)
    return _read_query(sql, params, "report_date")


def get_monthly_macro(start_date: str | None = None, end_date: str | None = None) -> pd.DataFrame:
    sql, params = _build_date_filtered_query("monthly_macro", start_date, end_date)
    return _read_query(sql, params, "month_date")


def get_latest_n_prices(n: int) -> pd.DataFrame:
    sql = "SELECT * FROM daily_prices ORDER BY date DESC LIMIT ?"
    df = _read_query(sql, (n,), "date")
    return df.sort_values("date").reset_index(drop=True) if not df.empty else df


def get_predictions(
    start_date: str | None = None,
    end_date: str | None = None,
    model_name: str | None = None,
) -> pd.DataFrame:
    sql = "SELECT * FROM predictions"
    params: list[str] = []
    clauses: list[str] = []
    if start_date:
        clauses.append("target_date >= ?")
        params.append(start_date)
    if end_date:
        clauses.append("target_date <= ?")
        params.append(end_date)
    if model_name:
        clauses.append("model_name = ?")
        params.append(model_name)
    if clauses:
        sql = f"{sql} WHERE {' AND '.join(clauses)}"
    sql = f"{sql} ORDER BY target_date, model_name"
    df = _read_query(sql, tuple(params))
    for column in ["prediction_date", "target_date", "created_at"]:
        if column in df.columns and not df.empty:
            df[column] = pd.to_datetime(df[column])
    return df


def get_pending_predictions() -> pd.DataFrame:
    sql = "SELECT * FROM predictions WHERE actual_price IS NULL ORDER BY target_date, model_name"
    return _post_process_predictions(_read_query(sql))


def _post_process_predictions(df: pd.DataFrame) -> pd.DataFrame:
    for column in ["prediction_date", "target_date", "created_at"]:
        if column in df.columns and not df.empty:
            df[column] = pd.to_datetime(df[column])
    return df


def get_model_performance(model_name: str | None = None) -> pd.DataFrame:
    sql = "SELECT * FROM model_performance"
    params: tuple[str, ...] = ()
    if model_name:
        sql += " WHERE model_name = ?"
        params = (model_name,)
    sql += " ORDER BY evaluation_date, model_name"
    df = _read_query(sql, params)
    if "evaluation_date" in df.columns and not df.empty:
        df["evaluation_date"] = pd.to_datetime(df["evaluation_date"])
    return df


def get_table_date_range(table_name: str) -> tuple[str | None, str | None]:
    if table_name not in ALLOWED_RANGE_TABLES:
        raise ValueError(f"Unsupported table for date range: {table_name}")
    date_column = DATE_COLUMN_MAP[table_name]
    sql = f'SELECT MIN("{date_column}") AS min_date, MAX("{date_column}") AS max_date FROM {table_name}'
    with get_connection() as connection:
        row = connection.execute(sql).fetchone()
    return (row["min_date"], row["max_date"]) if row else (None, None)


def get_table_row_count(table_name: str) -> int:
    valid_tables = ALLOWED_RANGE_TABLES | {"predictions", "model_performance"}
    if table_name not in valid_tables:
        raise ValueError(f"Unsupported table: {table_name}")
    with get_connection() as connection:
        row = connection.execute(f"SELECT COUNT(*) AS count FROM {table_name}").fetchone()
    return int(row["count"]) if row else 0
