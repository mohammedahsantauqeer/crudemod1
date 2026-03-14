from __future__ import annotations

import pandas as pd


def add_supply_chain_features(df: pd.DataFrame) -> pd.DataFrame:
    data = df.copy()
    data["inventory_delta_1w"] = data["crude_inventories"].diff(5)
    data["inventory_delta_4w"] = data["crude_inventories"].diff(20)
    data["inventory_surprise"] = data["inventory_delta_1w"] - data["inventory_delta_1w"].rolling(20).mean()
    data["cushing_delta_1w"] = data["cushing_inventories"].diff(5)
    data["cushing_inventory_ratio"] = data["cushing_inventories"] / data["crude_inventories"]
    data["production_delta_1w"] = data["production"].diff(5)
    data["production_delta_4w"] = data["production"].diff(20)
    data["refinery_utilization_level"] = data["refinery_utilization"]
    data["refinery_utilization_delta_1w"] = data["refinery_utilization"].diff(5)
    data["net_imports"] = data["crude_imports"] - data["crude_exports"]
    data["net_imports_delta_1w"] = data["net_imports"].diff(5)
    data["gasoline_inventory_delta_1w"] = data["gasoline_inventories"].diff(5)
    data["distillate_inventory_delta_1w"] = data["distillate_inventories"].diff(5)
    data["inventory_to_production_ratio"] = data["crude_inventories"] / data["production"]
    data["days_of_supply"] = (data["crude_inventories"] * 1000) / (data["production"] * 7)
    return data
