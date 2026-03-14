from __future__ import annotations

import pandas as pd


def add_lag_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["wti_close_lag_1"] = data["wti_close"].shift(1)
    data["wti_close_lag_5"] = data["wti_close"].shift(5)
    data["wti_return_lag_1"] = data["wti_return_1d"].shift(1)
    data["wti_return_lag_2"] = data["wti_return_1d"].shift(2)
    data["wti_return_lag_5"] = data["wti_return_1d"].shift(5)
    data["wti_volume_lag_1"] = data["wti_volume"].shift(1)
    data["inventory_delta_lag_1w"] = data["inventory_delta_1w"].shift(5)
    return data
