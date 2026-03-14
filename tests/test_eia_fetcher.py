from __future__ import annotations

import pandas as pd

from src.data_ingestion import eia_fetcher
from src.database.data_access import get_weekly_eia, upsert_weekly_eia
from src.database.schema import initialize_database


class FakeResponse:
    def __init__(self, payload, status_code=200):
        self.payload = payload
        self.status_code = status_code

    def raise_for_status(self):
        if self.status_code >= 400:
            raise RuntimeError("HTTP error")

    def json(self):
        return self.payload


class FakeGet:
    def __init__(self, failures=None):
        self.failures = failures or set()

    def __call__(self, url, params=None, timeout=30):
        series_id = (params or {}).get("facets[series][]")
        if series_id in self.failures:
            raise RuntimeError(f"forced failure for {series_id}")
        return FakeResponse(
            {
                "response": {
                    "data": [
                        {"period": "2024-01-05", "value": 100.0},
                        {"period": "2024-01-12", "value": 101.0},
                    ]
                }
            }
        )


def test_determine_fetch_range(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    start_date, end_date = eia_fetcher.determine_fetch_range()
    assert start_date == "1982-01-04"
    assert end_date is not None

    upsert_weekly_eia(
        pd.DataFrame(
            [{
                "report_date": end_date,
                "crude_inventories": 1.0,
                "cushing_inventories": 1.0,
                "production": 1.0,
                "refinery_utilization": 50.0,
                "crude_imports": 1.0,
                "crude_exports": 1.0,
                "gasoline_inventories": 1.0,
                "distillate_inventories": 1.0,
            }]
        )
    )
    assert eia_fetcher.determine_fetch_range() == (None, None)


def test_partial_failure_still_inserts(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    getter = FakeGet(failures={"WCRSTUS1"})

    result = eia_fetcher.fetch_eia_data(session_get=getter)
    stored = get_weekly_eia()

    assert len(result) == 2
    assert len(stored) == 2
    assert "crude_inventories" in stored.columns
    assert "cushing_inventories" in stored.columns
    assert stored["cushing_inventories"].isna().all()


def test_build_eia_url_uses_series_facet():
    url, params = eia_fetcher._build_eia_url("demo-key", "petroleum/stoc/wstk/data/", "WCESTUS1", "2024-01-01", "2024-01-31")

    assert url == "https://api.eia.gov/v2/petroleum/stoc/wstk/data/"
    assert params["frequency"] == "weekly"
    assert params["data[0]"] == "value"
    assert params["facets[series][]"] == "WCESTUS1"
    assert params["start"] == "2024-01-01"
    assert params["sort[0][column]"] == "period"
    assert params["sort[0][direction]"] == "asc"
    assert not any("area" in key for key in params)


def test_build_eia_url_supports_multiple_routes():
    url, params = eia_fetcher._build_eia_url("demo-key", "petroleum/move/wkly/data/", "WCRIMUS2", "2024-01-01", "2024-01-31")

    assert url == "https://api.eia.gov/v2/petroleum/move/wkly/data/"
    assert params["facets[series][]"] == "WCRIMUS2"


def test_uses_series_specific_start_dates_on_initial_fetch(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    captured = []

    def fake_get(url, params=None, timeout=30):
        captured.append((url, params))
        return FakeResponse({"response": {"data": []}})

    eia_fetcher.fetch_eia_data(session_get=fake_get)

    starts_by_series = {params["facets[series][]"]: params["start"] for _, params in captured}
    assert starts_by_series["WCESTUS1"] == "1982-01-04"
    assert starts_by_series["WCRSTUS1"] == "1991-01-04"
    assert starts_by_series["WCRFPUS2"] == "1991-01-04"
    assert starts_by_series["WPULEUS3"] == "1992-07-03"
    assert starts_by_series["WCRIMUS2"] == "1983-06-03"
    assert starts_by_series["WCREXUS2"] == "1991-02-08"
    assert starts_by_series["WGTSTUS1"] == "1991-01-04"
    assert starts_by_series["WDISTUS1"] == "1991-01-04"


def test_all_8_eia_series_present_in_config(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    config = eia_fetcher.load_config()

    assert set(config["eia_series"].keys()) == {
        "crude_inventories",
        "cushing_inventories",
        "production",
        "refinery_utilization",
        "crude_imports",
        "crude_exports",
        "gasoline_inventories",
        "distillate_inventories",
    }
