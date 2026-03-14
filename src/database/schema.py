from __future__ import annotations

from src.database.connection import get_connection
from src.utils.logger import get_logger


logger = get_logger("schema")


CREATE_TABLE_STATEMENTS = [
    """
    CREATE TABLE IF NOT EXISTS daily_prices (
        date TEXT PRIMARY KEY,
        wti_close REAL,
        wti_open REAL,
        wti_high REAL,
        wti_low REAL,
        wti_volume INTEGER,
        brent_close REAL,
        usd_index REAL,
        treasury_10y REAL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS weekly_eia (
        report_date TEXT PRIMARY KEY,
        crude_inventories REAL,
        cushing_inventories REAL,
        production REAL,
        refinery_utilization REAL,
        crude_imports REAL,
        crude_exports REAL,
        gasoline_inventories REAL,
        distillate_inventories REAL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS monthly_macro (
        month_date TEXT PRIMARY KEY,
        fed_funds_rate REAL,
        cpi REAL,
        industrial_production REAL,
        opec_production REAL
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        prediction_date TEXT NOT NULL,
        target_date TEXT NOT NULL,
        model_name TEXT NOT NULL,
        predicted_price REAL,
        predicted_direction TEXT,
        confidence_interval_low REAL,
        confidence_interval_high REAL,
        actual_price REAL DEFAULT NULL,
        prediction_error REAL DEFAULT NULL,
        created_at TEXT NOT NULL,
        UNIQUE(target_date, model_name)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS model_performance (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        evaluation_date TEXT NOT NULL,
        model_name TEXT NOT NULL,
        rolling_rmse_30d REAL,
        rolling_mae_30d REAL,
        directional_accuracy_30d REAL,
        UNIQUE(evaluation_date, model_name)
    )
    """,
]


def initialize_database() -> None:
    with get_connection() as connection:
        cursor = connection.cursor()
        for statement in CREATE_TABLE_STATEMENTS:
            cursor.execute(statement)
    logger.info("Database schema initialized successfully")


if __name__ == "__main__":
    initialize_database()
