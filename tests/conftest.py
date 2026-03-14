from __future__ import annotations

from pathlib import Path

import pytest


@pytest.fixture()
def temp_config(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    config_dir = tmp_path / "config"
    data_dir = tmp_path / "data"
    config_dir.mkdir(parents=True, exist_ok=True)
    data_dir.mkdir(parents=True, exist_ok=True)

    config_path = config_dir / "config.yaml"
    config_path.write_text(
        """
database:
  path: "data/test.db"

api_keys:
  eia: "${EIA_API_KEY}"
  fred: "${FRED_API_KEY}"

data_range:
  start_date: "2010-01-01"
  end_date: "today"

tickers:
  wti:
    symbol: "CL=F"
    start_date: "1983-04-04"
  brent:
    symbol: "BZ=F"
    start_date: "1988-06-23"
  usd_index:
    symbol: "DX-Y.NYB"
    start_date: "1985-01-02"
  treasury_10y:
    symbol: "^TNX"
    start_date: "1962-01-02"

eia_series:
  crude_inventories:
    id: "WCESTUS1"
    route: "petroleum/stoc/wstk/data/"
    start_date: "1982-01-04"
  cushing_inventories:
    id: "WCRSTUS1"
    route: "petroleum/stoc/wstk/data/"
    start_date: "1991-01-04"
  production:
    id: "WCRFPUS2"
    route: "petroleum/sum/sndw/data/"
    start_date: "1991-01-04"
  refinery_utilization:
    id: "WPULEUS3"
    route: "petroleum/pnp/wiup/data/"
    start_date: "1992-07-03"
  crude_imports:
    id: "WCRIMUS2"
    route: "petroleum/move/wkly/data/"
    start_date: "1983-06-03"
  crude_exports:
    id: "WCREXUS2"
    route: "petroleum/move/wkly/data/"
    start_date: "1991-02-08"
  gasoline_inventories:
    id: "WGTSTUS1"
    route: "petroleum/stoc/wstk/data/"
    start_date: "1991-01-04"
  distillate_inventories:
    id: "WDISTUS1"
    route: "petroleum/stoc/wstk/data/"
    start_date: "1991-01-04"

fred_series:
  fed_funds_rate:
    id: "FEDFUNDS"
    start_date: "1954-07-01"
  cpi:
    id: "CPIAUCSL"
    start_date: "1947-01-01"
  industrial_production:
    id: "INDPRO"
    start_date: "1919-01-01"

opec:
  csv_path: "data/opec_production.csv"

backups:
  path: "data/backups/"

retry:
  max_attempts: 1
  delay_seconds: 0
""".strip(),
        encoding="utf-8",
    )
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("EIA_API_KEY", "test-eia")
    monkeypatch.setenv("FRED_API_KEY", "test-fred")
    return config_path
