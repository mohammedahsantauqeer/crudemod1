from __future__ import annotations

import pandas as pd

from src.database.data_access import get_daily_prices, get_monthly_macro, get_weekly_eia
from src.utils.logger import get_logger


logger = get_logger("data_loader")


def load_data() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    daily = get_daily_prices(start_date="2010-01-01")
    weekly = get_weekly_eia(start_date="2010-01-01")
    monthly = get_monthly_macro(start_date="2009-12-01")

    daily = daily.set_index("date").sort_index()
    weekly = weekly.set_index("report_date").sort_index()
    monthly = monthly.set_index("month_date").sort_index()

    logger.info(
        "Loaded dataframes: daily=%s, weekly=%s, monthly=%s",
        daily.shape,
        weekly.shape,
        monthly.shape,
    )
    return daily, weekly, monthly
