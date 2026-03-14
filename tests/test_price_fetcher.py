from __future__ import annotations

import pandas as pd

from src.data_ingestion import price_fetcher
from src.database.data_access import get_daily_prices, upsert_daily_prices
from src.database.schema import initialize_database


class DummyDownload:
    def __init__(self, responses):
        self.responses = responses
        self.calls = []

    def __call__(self, ticker: str, start_date: str, end_date: str):
        self.calls.append((ticker, start_date, end_date))
        return self.responses.get(ticker, pd.DataFrame())


def _history_frame():
    index = pd.to_datetime(["2024-01-02", "2024-01-03"])
    return pd.DataFrame(
        {
            "Open": [70.0, 71.0],
            "High": [72.0, 73.0],
            "Low": [69.0, 70.5],
            "Close": [71.5, 72.4],
            "Volume": [1000, 1100],
        },
        index=index,
    )


def _multiindex_history_frame():
    base = _history_frame()
    base.columns = pd.MultiIndex.from_tuples([(column, "CL=F") for column in base.columns], names=["Price", "Ticker"])
    return base


def test_determine_fetch_range(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()

    start_date, end_date = price_fetcher.determine_fetch_range()
    assert start_date == "1962-01-02"
    assert end_date is not None

    upsert_daily_prices(
        pd.DataFrame(
            [{
                "date": end_date,
                "wti_close": 70.0,
                "wti_open": 69.0,
                "wti_high": 71.0,
                "wti_low": 68.0,
                "wti_volume": 1000,
                "brent_close": 74.0,
                "usd_index": 101.0,
                "treasury_10y": 4.1,
            }]
        )
    )
    assert price_fetcher.determine_fetch_range() == (None, None)


def test_skip_when_up_to_date(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    _, end_date = price_fetcher.determine_fetch_range()
    upsert_daily_prices(
        pd.DataFrame(
            [{
                "date": end_date,
                "wti_close": 70.0,
                "wti_open": 69.0,
                "wti_high": 71.0,
                "wti_low": 68.0,
                "wti_volume": 1000,
                "brent_close": 74.0,
                "usd_index": 101.0,
                "treasury_10y": 4.1,
            }]
        )
    )

    result = price_fetcher.fetch_prices(download_func=DummyDownload({}))
    assert result.empty


def test_empty_response_handled(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()

    result = price_fetcher.fetch_prices(download_func=DummyDownload({}))
    assert result.empty
    assert get_daily_prices().empty


def test_data_written_after_fetch(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    history = _history_frame()
    downloader = DummyDownload({
        "CL=F": history,
        "BZ=F": history[["Close"]],
        "DX-Y.NYB": history[["Close"]],
        "^TNX": history[["Close"]],
    })

    result = price_fetcher.fetch_prices(download_func=downloader)
    stored = get_daily_prices()

    assert len(result) == 2
    assert len(stored) == 2
    assert {"wti_close", "brent_close", "usd_index", "treasury_10y"}.issubset(stored.columns)


def test_multiindex_history_is_flattened_before_write(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    multi = _multiindex_history_frame()
    downloader = DummyDownload({
        "CL=F": multi,
        "BZ=F": _history_frame()[["Close"]],
        "DX-Y.NYB": _history_frame()[["Close"]],
        "^TNX": _history_frame()[["Close"]],
    })

    price_fetcher.fetch_prices(download_func=downloader)
    stored = get_daily_prices()

    assert stored["date"].notna().all()
    assert list(stored["date"].dt.strftime("%Y-%m-%d")) == ["2024-01-02", "2024-01-03"]


def test_uses_series_specific_start_dates_on_initial_fetch(temp_config, monkeypatch):
    monkeypatch.setattr("src.utils.config_loader.DEFAULT_CONFIG_PATH", temp_config)
    initialize_database()
    downloader = DummyDownload({})

    price_fetcher.fetch_prices(download_func=downloader)

    assert ("CL=F", "1983-04-04") in [(ticker, start_date) for ticker, start_date, _ in downloader.calls]
    assert ("BZ=F", "1988-06-23") in [(ticker, start_date) for ticker, start_date, _ in downloader.calls]
    assert ("DX-Y.NYB", "1985-01-02") in [(ticker, start_date) for ticker, start_date, _ in downloader.calls]
    assert ("^TNX", "1962-01-02") in [(ticker, start_date) for ticker, start_date, _ in downloader.calls]
