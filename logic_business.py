"""Business-dashboard API built from the shared daily sales frame."""

import numpy as np
import pandas as pd

from forecasting import evaluate_forecast
from retail_data import SalesDataset, load_sales
from logic_stocks import inventory_rows


def growth(current, previous):
    return float(100 * (current - previous) / abs(previous)) if previous else None


def chart_points(series, forecast=False):
    return [{"date": date.date().isoformat(), "sales": float(value), "forecast": forecast}
            for date, value in series.items()]


def ranked_rows(frame, column, label, limit=12):
    groups = frame.groupby(column, dropna=True)[["revenue", "quantity"]].sum(min_count=1)
    return [{label: str(key), "sales": float(row["revenue"]),
             "quantity": float(row["quantity"]) if pd.notna(row["quantity"]) else None, "badge": "Historical"}
            for key, row in groups.sort_values("revenue", ascending=False, kind="stable").head(limit).iterrows()]


def analyze_sales_data(source: str | SalesDataset) -> dict:
    dataset = source if isinstance(source, SalesDataset) else load_sales(source)
    rows = dataset.rows.copy()
    if not rows["category"].notna().any():
        rows["category"] = rows["product"]
        distribution_type = "Product"
    else:
        distribution_type = "Category"
    rows["category"] = rows["category"].fillna("Unclassified")
    daily = dataset.daily("revenue")
    latest = daily.index[-1]
    forecast = evaluate_forecast(daily)
    last_month = rows.loc[rows["date"].dt.to_period("M") == latest.to_period("M")]
    best = ranked_rows(last_month, "product", "product", limit=1)
    stock_rows = inventory_rows(dataset)
    complete_stock = bool(stock_rows) and all(row["recorded_stock"] is not None for row in stock_rows)
    combined_stock = sum(row["recorded_stock"] for row in stock_rows) if complete_stock else None
    # Stock cards are capped at 50 items, so the inventory aggregate uses
    # exactly the same items and horizon for which a forecast exists.
    stock_daily = np.sum([row["forecast_values"] for row in stock_rows], axis=0) if stock_rows else np.array([])
    predicted_units = float(stock_daily.sum()) if len(stock_daily) else None
    reorder_alerts = [{
        "product": row["product"], "severity": "critical" if row["recorded_stock"] == 0 else "warning",
        "days_left": int(row["recorded_stock"] / (row["forecast_30d"] / 30)),
        "current_stock": row["recorded_stock"], "urgency_msg": "Review stock and supplier lead time",
        "reorder_text": f"Rule-based reorder point: {row['rop']} units.", "impact_msg": "Stock is a recorded snapshot.",
    } for row in stock_rows if row["recorded_stock"] is not None and row["forecast_30d"] > 0 and row["recorded_stock"] <= row["rop"]]
    shortage = max(0, predicted_units - combined_stock) if complete_stock else None
    period_30 = rows[rows["date"] >= latest - pd.Timedelta(days=29)]
    period_90 = rows[rows["date"] >= latest - pd.Timedelta(days=89)]

    def distribution(frame):
        total = frame["revenue"].sum()
        groups = ranked_rows(frame, "category", "category")
        return [{**group, "percentage": float(group["sales"] / total * 100) if total > 0 else None}
                for group in groups if group["sales"] > 0]

    categories_30 = distribution(period_30)
    top_category = categories_30[0]["category"] if categories_30 else "Unavailable"
    drill = {key: ranked_rows(group, "product", "product")
             for key, group in period_30.groupby("category")
             if key in {category["category"] for category in categories_30}}
    estimate_30 = float(forecast.values.iloc[:30].sum())
    estimate_90 = float(forecast.values.sum())
    change = growth(estimate_30, daily.tail(30).sum()) if len(daily) >= 30 else None
    recommendations = []
    if reorder_alerts:
        recommendations.append({"category": "Inventory", "action": "Review reorder points", "severity": "critical",
                                "impact": "Check stock with the latest supplier data.",
                                "reason": f"{len(reorder_alerts)} recorded stocks are at or below their planning threshold."})
    if change is not None and abs(change) >= 5:
        recommendations.append({"category": "Sales", "action": "Review the demand plan", "severity": "medium",
                                "impact": "Adjust 30-day planning assumptions.",
                                "reason": f"The 30-day point projection differs from the last 30 days by {change:+.1f}%."})
    holdout = [{"date": date.date().isoformat(), "actual": float(row["actual"]), "predicted": float(row["predicted"])}
               for date, row in forecast.holdout.iterrows()]
    monthly = chart_points(daily.resample("MS").sum().tail(12)) + chart_points(forecast.values.resample("MS").sum(), True)
    # The first forecast month can share a month with history. Keep the actual
    # and forecast portions visible with distinct chart labels.
    days = chart_points(daily.tail(365)) + chart_points(forecast.values, True)
    return {
        "total_records": len(rows), "columns": dataset.columns, "ai_model_used": forecast.method,
        "distribution_type": distribution_type, "category_total_30d": float(period_30["revenue"].sum()),
        "category_distribution_30d": categories_30, "category_distribution_90d": distribution(period_90),
        "category_drilldown": drill,
        "top_products_30d": ranked_rows(period_30, "product", "product"),
        "top_products_90d": ranked_rows(period_90, "product", "product"),
        "time_series_daily": days, "time_series": days, "time_series_monthly": monthly,
        "forecast_30d": {"sales": {"value": estimate_30, "growth": change}, "inventory": {
            "value": predicted_units, "total_stock_level": combined_stock, "expected_shortage": shortage,
            "health_status": "Stock data required" if shortage is None else ("Review stock" if shortage else "No aggregate shortage"),
            "status_detail": f"Planning demand for {len(stock_rows)} tracked items over 30 days.",
            "message": "Item-level planning forecasts. Enter observed stock on the Stocks page to run a scenario.",
        }},
        "forecast_90d": {"sales": {"value": estimate_90, "growth": growth(estimate_90, daily.tail(90).sum()) if len(daily) >= 90 else None}},
        "inventory_forecast_30d": [{"week": f"Days {start + 1}–{min(start + 7, 30)}",
                                    "quantity": float(stock_daily[start:start + 7].sum())}
                                   for start in range(0, len(stock_daily), 7)],
        "kpis": {
            "total_revenue": float(daily.sum()), "todays_sales": float(daily.iloc[-1]),
            "forecast_tomorrow": float(forecast.values.iloc[0]),
            "sales_vs_yesterday": growth(daily.iloc[-1], daily.iloc[-2]) if len(daily) > 1 else None,
            "week_sales": float(daily.tail(7).sum()), "best_seller_month": best[0]["product"] if best else None,
            "week_growth": growth(daily.tail(7).sum(), daily.iloc[-14:-7].sum()) if len(daily) >= 14 else None,
        },
        "inventory_alerts": reorder_alerts, "recommendations": recommendations,
        "ai_summary": {"trend": "Unavailable" if change is None else ("Rising" if change > 0 else "Falling" if change < 0 else "Flat"),
                       "top_category": top_category, "growth_pct": change},
        "evaluation": {"selected": forecast.method, "horizon": forecast.horizon_scored, "metrics": forecast.test_metrics,
                       "comparison": forecast.comparison, "holdout": holdout},
    }
