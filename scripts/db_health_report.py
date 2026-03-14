from __future__ import annotations

import sqlite3
from pathlib import Path
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DB_PATH = PROJECT_ROOT / "data" / "crude_oil_forecasting.db"
CORE_TABLES: dict[str, str] = {
    "daily_prices": "date",
    "weekly_eia": "report_date",
    "monthly_macro": "month_date",
    "predictions": "target_date",
    "model_performance": "evaluation_date",
}


def _read_table(conn: sqlite3.Connection, table_name: str) -> pd.DataFrame:
    return pd.read_sql_query(f"SELECT * FROM {table_name}", conn)


def _date_range(conn: sqlite3.Connection, table_name: str, date_column: str) -> tuple[str | None, str | None]:
    row = conn.execute(
        f'SELECT MIN([{date_column}]) AS min_date, MAX([{date_column}]) AS max_date FROM {table_name}'
    ).fetchone()
    if row is None:
        return None, None
    return row[0], row[1]


def _row_count(conn: sqlite3.Connection, table_name: str) -> int:
    return int(conn.execute(f"SELECT COUNT(*) FROM {table_name}").fetchone()[0])


def _duplicate_count(conn: sqlite3.Connection, table_name: str, key_columns: Iterable[str]) -> int:
    keys = ", ".join(f"[{column}]" for column in key_columns)
    row = conn.execute(
        f"SELECT COALESCE(SUM(cnt - 1), 0) FROM (SELECT COUNT(*) AS cnt FROM {table_name} GROUP BY {keys} HAVING COUNT(*) > 1)"
    ).fetchone()
    return int(row[0]) if row and row[0] is not None else 0


def _null_percentages(df: pd.DataFrame, threshold: float = 10.0) -> dict[str, float]:
    if df.empty:
        return {}
    pct = (df.isna().mean() * 100).round(2)
    return {column: value for column, value in pct.to_dict().items() if value >= threshold}


def _print_section(title: str) -> None:
    print(f"\n=== {title} ===")


def main() -> None:
    if not DB_PATH.exists():
        raise SystemExit(f"Database not found: {DB_PATH}")

    conn = sqlite3.connect(DB_PATH)
    try:
        _print_section("Database health report")
        print(f"Database: {DB_PATH}")

        for table_name, date_column in CORE_TABLES.items():
            df = _read_table(conn, table_name)
            row_count = _row_count(conn, table_name)
            min_date, max_date = _date_range(conn, table_name, date_column) if date_column in df.columns else (None, None)

            if table_name == "daily_prices":
                duplicates = _duplicate_count(conn, table_name, ["date"])
            elif table_name == "weekly_eia":
                duplicates = _duplicate_count(conn, table_name, ["report_date"])
            elif table_name == "monthly_macro":
                duplicates = _duplicate_count(conn, table_name, ["month_date"])
            elif table_name == "predictions":
                duplicates = _duplicate_count(conn, table_name, ["target_date", "model_name"])
            else:
                duplicates = _duplicate_count(conn, table_name, ["evaluation_date", "model_name"])

            _print_section(table_name)
            print(f"rows: {row_count}")
            print(f"date_range: {min_date} -> {max_date}")
            print(f"duplicate_rows_on_key: {duplicates}")

            high_nulls = _null_percentages(df)
            if high_nulls:
                print("null_percentages>=10%:")
                for column, value in sorted(high_nulls.items(), key=lambda item: item[1], reverse=True):
                    print(f"  - {column}: {value}%")
            else:
                print("null_percentages>=10%: none")

        _print_section("Module 1 readiness")
        checks = {
            "daily_prices_non_empty": _row_count(conn, "daily_prices") > 0,
            "weekly_eia_non_empty": _row_count(conn, "weekly_eia") > 0,
            "monthly_macro_non_empty": _row_count(conn, "monthly_macro") > 0,
            "production_has_data": int(conn.execute("SELECT COUNT(*) FROM weekly_eia WHERE production IS NOT NULL").fetchone()[0]) > 0,
            "refinery_utilization_has_data": int(conn.execute("SELECT COUNT(*) FROM weekly_eia WHERE refinery_utilization IS NOT NULL").fetchone()[0]) > 0,
            "crude_imports_has_data": int(conn.execute("SELECT COUNT(*) FROM weekly_eia WHERE crude_imports IS NOT NULL").fetchone()[0]) > 0,
            "crude_exports_has_data": int(conn.execute("SELECT COUNT(*) FROM weekly_eia WHERE crude_exports IS NOT NULL").fetchone()[0]) > 0,
            "predictions_empty": _row_count(conn, "predictions") == 0,
            "model_performance_empty": _row_count(conn, "model_performance") == 0,
        }
        for name, passed in checks.items():
            print(f"{name}: {'PASS' if passed else 'FAIL'}")
    finally:
        conn.close()


if __name__ == "__main__":
    main()
