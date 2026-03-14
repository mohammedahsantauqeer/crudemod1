from __future__ import annotations

import pandas as pd


def add_macro_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["fed_funds_rate_level"] = data["fed_funds_rate"]
    data["fed_funds_rate_change"] = data["fed_funds_rate"].diff(21)
    data["cpi_yoy_change"] = (data["cpi"] - data["cpi"].shift(252)) / data["cpi"].shift(252)
    data["cpi_mom_change"] = (data["cpi"] - data["cpi"].shift(21)) / data["cpi"].shift(21)
    data["industrial_production_yoy"] = (data["industrial_production"] - data["industrial_production"].shift(252)) / data["industrial_production"].shift(252)
    data["industrial_production_mom"] = (data["industrial_production"] - data["industrial_production"].shift(21)) / data["industrial_production"].shift(21)
    data["real_rate"] = data["fed_funds_rate"] - (data["cpi_yoy_change"] * 100)
    data["usd_index_return_5d"] = data["usd_index"].pct_change(5)
    data["usd_index_return_21d"] = data["usd_index"].pct_change(21)
    data["treasury_spread_change"] = data["treasury_10y"].diff(1)
    return data
