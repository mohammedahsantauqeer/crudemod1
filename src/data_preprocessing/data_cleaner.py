from __future__ import annotations

import pandas as pd

from src.utils.logger import get_logger


logger = get_logger("data_cleaner")

REQUIRED_COLUMNS = [
    "wti_close",
    "wti_open",
    "wti_high",
    "wti_low",
    "wti_volume",
    "brent_close",
    "usd_index",
    "treasury_10y",
    "crude_inventories",
    "cushing_inventories",
    "production",
    "refinery_utilization",
    "crude_imports",
    "crude_exports",
    "gasoline_inventories",
    "distillate_inventories",
    "fed_funds_rate",
    "cpi",
    "industrial_production",
]


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy().sort_index()
    cleaned = cleaned[~cleaned.index.duplicated(keep="last")]

    available_required = [column for column in REQUIRED_COLUMNS if column in cleaned.columns]
    cleaned = cleaned.dropna(subset=available_required).copy()

    checks = {
        "negative_inventories": [
            "crude_inventories",
            "cushing_inventories",
            "gasoline_inventories",
            "distillate_inventories",
        ],
        "negative_production": ["production"],
        "bad_refinery_utilization": ["refinery_utilization"],
        "zero_price": ["wti_close"],
    }

    for column in checks["negative_inventories"] + checks["negative_production"]:
        if column in cleaned.columns and (cleaned[column] < 0).any():
            logger.warning("Found negative values in %s", column)

    if "refinery_utilization" in cleaned.columns:
        invalid_refinery = ~cleaned["refinery_utilization"].between(0, 100, inclusive="both")
        if invalid_refinery.any():
            logger.warning("Found refinery_utilization values outside 0-100")

    if "wti_close" in cleaned.columns and (cleaned["wti_close"] == 0).any():
        logger.warning("Found zero prices in wti_close")

    for column in cleaned.columns:
        cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    cleaned = cleaned.dropna(subset=available_required).copy()

    logger.info("Cleaned dataframe shape: %s", cleaned.shape)
    return cleaned
