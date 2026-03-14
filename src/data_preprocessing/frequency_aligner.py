from __future__ import annotations

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger("frequency_aligner")


def align_frequencies(
    daily_prices: pd.DataFrame,
    weekly_eia: pd.DataFrame,
    monthly_macro: pd.DataFrame,
) -> pd.DataFrame:
    daily_index = daily_prices.index
    weekly_daily = weekly_eia.reindex(daily_index).ffill()
    monthly_daily = monthly_macro.reindex(daily_index).ffill()

    merged = daily_prices.join(weekly_daily, how="inner").join(monthly_daily, how="inner")
    merged = merged.sort_index()
    logger.info("Aligned dataframe shape: %s", merged.shape)
    return merged
