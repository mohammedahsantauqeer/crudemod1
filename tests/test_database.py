from __future__ import annotations

import pandas as pd

from src.database import data_access
from src.database.schema import initialize_database
from src.utils.config_loader import load_config


def test_schema_initializes_tables_twice(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    initialize_database()

    assert load_config(temp_config)["database"]["path"] == "data/test.db"
    assert data_access.get_table_row_count("daily_prices") == 0


def test_upsert_and_reads(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()

    daily_first = pd.DataFrame(
        [{
            "date": "2024-01-01",
            "wti_close": 70.0,
            "wti_open": 69.0,
            "wti_high": 71.0,
            "wti_low": 68.5,
            "wti_volume": 1000,
            "brent_close": 74.0,
            "usd_index": 101.2,
            "treasury_10y": 4.1,
        }]
    )
    daily_second = daily_first.copy()
    daily_second.loc[0, "wti_close"] = 71.5

    data_access.upsert_daily_prices(daily_first)
    data_access.upsert_daily_prices(daily_second)

    result = data_access.get_daily_prices()
    assert len(result) == 1
    assert result.loc[0, "wti_close"] == 71.5
    assert pd.api.types.is_datetime64_any_dtype(result["date"])

    weekly = pd.DataFrame(
        [{
            "report_date": "2024-01-05",
            "crude_inventories": 430.2,
            "cushing_inventories": 30.1,
            "production": 13.2,
            "refinery_utilization": 89.5,
            "crude_imports": 6.1,
            "crude_exports": 4.8,
            "gasoline_inventories": 220.0,
            "distillate_inventories": 115.0,
        }]
    )
    macro = pd.DataFrame(
        [{
            "month_date": "2024-01-01",
            "fed_funds_rate": 5.33,
            "cpi": 312.0,
            "industrial_production": 102.1,
            "opec_production": None,
        }]
    )
    data_access.upsert_weekly_eia(weekly)
    data_access.upsert_monthly_macro(macro)
    data_access.insert_prediction("2024-01-01", "2024-01-02", "xgb", 72.4, "up", 71.0, 73.8)
    data_access.update_actual_price("2024-01-02", "xgb", 73.0)
    data_access.insert_model_performance("2024-01-31", "xgb", 1.2, 0.8, 0.65)

    predictions = data_access.get_predictions(model_name="xgb")
    pending = data_access.get_pending_predictions()
    performance = data_access.get_model_performance("xgb")

    assert len(data_access.get_weekly_eia()) == 1
    assert len(data_access.get_monthly_macro()) == 1
    assert len(predictions) == 1
    assert pending.empty
    assert len(performance) == 1
    assert data_access.get_table_row_count("predictions") == 1
    assert data_access.get_table_date_range("daily_prices") == ("2024-01-01", "2024-01-01")


def test_latest_n_prices(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    daily = pd.DataFrame(
        [
            {
                "date": f"2024-01-0{i}",
                "wti_close": 70 + i,
                "wti_open": 69 + i,
                "wti_high": 71 + i,
                "wti_low": 68 + i,
                "wti_volume": 1000 + i,
                "brent_close": 74 + i,
                "usd_index": 100 + i,
                "treasury_10y": 4 + i / 10,
            }
            for i in range(1, 6)
        ]
    )
    data_access.upsert_daily_prices(daily)
    latest = data_access.get_latest_n_prices(3)

    assert list(latest["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-03", "2024-01-04", "2024-01-05"]
