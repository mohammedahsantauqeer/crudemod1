from __future__ import annotations

import pandas as pd

from src.data_ingestion.eia_fetcher import fetch_eia_data
from src.data_ingestion.macro_fetcher import fetch_macro_data
from src.data_ingestion.price_fetcher import fetch_prices
from src.database.data_access import get_table_date_range, get_table_row_count
from src.database.schema import initialize_database
from src.utils.logger import get_logger


logger = get_logger("backfill")


def _null_percentage_summary(df: pd.DataFrame) -> dict[str, float]:
    if df.empty:
        return {}
    percentages = (df.isna().mean() * 100).round(2)
    return {column: value for column, value in percentages.items() if value > 50}


def run_backfill() -> dict[str, dict[str, object]]:
    initialize_database()
    fetch_prices()
    fetch_eia_data()
    fetch_macro_data()

    summary: dict[str, dict[str, object]] = {}
    loaders = {
        "daily_prices": None,
        "weekly_eia": None,
        "monthly_macro": None,
    }
    for table_name in loaders:
        summary[table_name] = {
            "row_count": get_table_row_count(table_name),
            "date_range": get_table_date_range(table_name),
        }
    logger.info("Backfill summary: %s", summary)
    return summary


if __name__ == "__main__":
    run_backfill()
