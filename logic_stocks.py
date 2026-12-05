"""SKU-level demand baselines and explicit stock planning assumptions."""

from hashlib import sha256
from math import ceil, sqrt

import numpy as np
import pandas as pd

from retail_data import DataError, SalesDataset, load_sales

LEAD_DAYS = 7
DEFAULT_SCENARIO_STOCK = 100


def inventory_rows(dataset: SalesDataset, default_stock=DEFAULT_SCENARIO_STOCK):
    rows = dataset.rows
    grain = "product" if rows["product"].notna().any() else "category"
    demand = rows.loc[rows["quantity"].notna() & rows[grain].notna()].copy()
    if demand.empty:
        return []
    demand["units"] = demand["quantity"].clip(lower=0)
    history_end = demand["date"].max()
    calendar = pd.date_range(max(demand["date"].min(), history_end - pd.Timedelta(days=364)), history_end)
    selections = demand.groupby(grain)["units"].sum().nlargest(50).index
    upcoming = pd.date_range(history_end + pd.Timedelta(days=1), periods=30)
    output = []
    for name, product in demand[demand[grain].isin(selections)].groupby(grain):
        observed = product.groupby("date")["units"].sum().reindex(calendar, fill_value=0)
        # Seasonality can be applied when the item's history spans four weeks.
        item_age = (history_end - product["date"].min()).days + 1
        seasonal = item_age >= 28
        prediction = np.resize(observed.iloc[-7:].to_numpy(), 30) if seasonal else np.repeat(observed.tail(7).mean(), 30)
        daily_rate = float(prediction.mean())
        buffer = ceil(float(observed.tail(30).std(ddof=0)) * 1.65 * sqrt(LEAD_DAYS))
        reorder_point = ceil(float(prediction[:LEAD_DAYS].sum())) + buffer
        target = max(reorder_point, ceil(float(prediction.sum())) + buffer)
        measured = product.loc[product["stock"].ge(0), "stock"] if grain == "product" else pd.Series(dtype=float)
        recorded = int(measured.iloc[-1]) if len(measured) else None
        start_stock = recorded if recorded is not None else default_stock
        crossing = np.flatnonzero(start_stock - np.r_[0, np.cumsum(prediction)] <= reorder_point)
        alert = (f"Threshold reached in {int(crossing[0])} days at starting stock."
                 if len(crossing) else "Threshold not reached in the 30-day scenario.")
        actual = observed.tail(30)
        output.append({
            "id": sha256(str(name).encode()).hexdigest()[:16],
            "product": str(name), "category": (str(product["category"].dropna().iloc[-1])
                                                if product["category"].notna().any() else "Uncategorized"),
            "avg_daily_sales": round(float(observed.tail(30).mean()), 2),
            "forecast_30d": float(prediction.sum()), "recorded_stock": recorded,
            "safety_stock": buffer, "target_stock": target, "rop": reorder_point,
            "rop_alert": alert, "velocity": "Active demand" if daily_rate > 0 else "No recent demand",
            "current_stock_default": start_stock, "stock_source": "Recorded snapshot" if recorded is not None else "Scenario input",
            "forecast_method": "Weekly seasonal naive" if seasonal else "Trailing 7-day mean",
            "history_dates": actual.index.strftime("%Y-%m-%d").tolist(), "history_values": actual.tolist(),
            "forecast_dates": upcoming.strftime("%Y-%m-%d").tolist(), "forecast_values": prediction.tolist(),
        })
    return output


def process_restock_data(source, default_stock=DEFAULT_SCENARIO_STOCK):
    dataset = source if isinstance(source, SalesDataset) else load_sales(source)
    rows = inventory_rows(dataset, default_stock)
    if not rows:
        raise DataError("Add quantities and product or category labels to see stock planning.")
    output = {}
    for item in sorted(rows, key=lambda row: (-row["forecast_30d"], row["product"])):
        output.setdefault(item["category"], []).append(item)
    return output, None
