from __future__ import annotations

from pathlib import Path

import pandas as pd

from src.data_ingestion import macro_fetcher
from src.database.data_access import get_monthly_macro, upsert_monthly_macro
from src.database.schema import initialize_database


class FakeFred:
    def __init__(self, api_key=None):
        self.api_key = api_key

    def get_series(self, series_id, observation_start=None, observation_end=None):
        index = pd.to_datetime(["2024-01-31", "2024-02-29"])
        values = {
            "FEDFUNDS": [5.33, 5.33],
            "CPIAUCSL": [312.0, 313.0],
            "INDPRO": [102.1, 102.5],
        }
        return pd.Series(values[series_id], index=index)


def test_determine_fetch_range(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    start_date, end_date = macro_fetcher.determine_fetch_range()
    assert start_date == "1919-01-01"
    assert end_date is not None

    upsert_monthly_macro(
        pd.DataFrame(
            [{
                "month_date": end_date[:7] + "-01",
                "fed_funds_rate": 5.0,
                "cpi": 300.0,
                "industrial_production": 100.0,
                "opec_production": None,
            }]
        )
    )


def test_month_date_normalization_and_insert(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    tmp_root = Path(temp_config).parent.parent
    opec_path = tmp_root / "data" / "opec_production.csv"
    opec_path.write_text("month_date,opec_production\n2024-01-15,28.4\n", encoding="utf-8")

    result = macro_fetcher.fetch_macro_data(fred_factory=FakeFred)
    stored = get_monthly_macro()

    assert len(result) == 2
    assert len(stored) == 2
    assert list(stored["month_date"].dt.strftime("%Y-%m-%d")) == ["2024-01-01", "2024-02-01"]
    assert stored.loc[0, "opec_production"] == 28.4


def test_uses_series_specific_start_dates_on_initial_fetch(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    calls = []

    class TrackingFred(FakeFred):
        def get_series(self, series_id, observation_start=None, observation_end=None):
            calls.append((series_id, observation_start, observation_end))
            return super().get_series(series_id, observation_start=observation_start, observation_end=observation_end)

    macro_fetcher.fetch_macro_data(fred_factory=TrackingFred)

    starts_by_series = {series_id: start for series_id, start, _ in calls}
    assert starts_by_series["FEDFUNDS"] == "1954-07-01"
    assert starts_by_series["CPIAUCSL"] == "1947-01-01"
    assert starts_by_series["INDPRO"] == "1919-01-01"
