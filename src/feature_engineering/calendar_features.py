from __future__ import annotations

import pandas as pd


def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["day_of_week"] = data.index.dayofweek
    data["month"] = data.index.month
    data["quarter"] = data.index.quarter
    data["is_eia_report_day"] = (data["day_of_week"] == 2).astype(int)
    data["days_since_eia_report"] = data["day_of_week"].apply(lambda x: x - 2 if x >= 2 else x + 3)
    return data
