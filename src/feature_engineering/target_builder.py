from __future__ import annotations

import pandas as pd


def add_targets(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["target_return_1d"] = data["wti_close"].shift(-1) / data["wti_close"] - 1
    data["target_direction_1d"] = (data["target_return_1d"] > 0).astype("Int64")
    data.loc[data["target_return_1d"].isna(), "target_direction_1d"] = pd.NA
    return data
