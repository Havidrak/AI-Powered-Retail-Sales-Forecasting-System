"""Observed customer analytics and reproducible RFM segmentation."""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from retail_data import DataError, SalesDataset, load_sales

FEATURES = ["recency_days", "purchase_count", "total_spent"]
COLORS = ["#315cb5", "#c76e18", "#1b826e", "#8858ad", "#ac4663"]


@dataclass
class Segments:
    customers: pd.DataFrame
    features: np.ndarray
    scores: dict[int, float]
    k: int | None
    order_basis: str
    rejected_sizes: dict[int, int]
    min_size: int

    @property
    def silhouette(self) -> float | None:
        return self.scores.get(self.k)


def segment_customers(dataset: SalesDataset) -> Segments:
    transactions = dataset.rows.dropna(subset=["customer"]).loc[lambda frame: frame["revenue"].gt(0)].copy()
    if transactions.empty:
        raise DataError("Customer analytics requires usable customer IDs and positive dated sales.")
    reference = dataset.rows["date"].max() + pd.Timedelta(days=1)
    # Blank order IDs are measured as customer purchase days. Mixed identifiers
    # prefer a documented purchase-day proxy so frequency is comparable.
    use_orders = bool(transactions["order"].notna().all())
    transactions["key"] = transactions["date"].dt.strftime("%Y-%m-%d")
    if use_orders:
        transactions["key"] += "/" + transactions["order"].astype(str)
    transactions["weekend"] = transactions["date"].dt.dayofweek >= 5
    grouped = transactions.groupby("customer", sort=True)
    customers = grouped.agg(total_spent=("revenue", "sum"), last=("date", "max"),
                            purchase_count=("key", "nunique"), weekend_ratio=("weekend", "mean"))
    customers["recency_days"] = (reference - customers["last"]).dt.days
    customers["status"] = np.select([customers["recency_days"].le(30), customers["recency_days"].le(90)],
                                    ["Recent", "30–90 days"], default="Over 90 days")
    logged = np.log1p(customers[FEATURES])
    # Limit extreme leverage in the clustering features only. Report spend
    # and frequency from the original observed profiles.
    clipped = logged.clip(upper=logged.quantile(0.995), axis="columns")
    features = StandardScaler().fit_transform(clipped)
    scores = {}
    assignments = {}
    rejected_sizes = {}
    minimum_size = max(5, ceil(0.01 * len(customers)))
    distinct = len(clipped.drop_duplicates())
    if len(customers) >= 20 and distinct > 2:
        with threadpool_limits(limits=1):
            for k in range(2, min(5, distinct - 1) + 1):
                labels = KMeans(n_clusters=k, n_init=20, random_state=42).fit_predict(features)
                sizes = np.bincount(labels, minlength=k)
                if np.any(sizes < minimum_size):
                    rejected_sizes[k] = int(sizes.min())
                    continue
                if len(features) > 2000:
                    sample = np.random.default_rng(42).choice(len(features), 2000, replace=False)
                    if len(np.unique(labels[sample])) != k:
                        continue
                    score = silhouette_score(features[sample], labels[sample])
                else:
                    score = silhouette_score(features, labels)
                scores[k] = float(score)
                assignments[k] = labels
    best = max(scores, key=scores.get) if scores else None
    customers["cluster_name"] = "Unsegmented"
    if best is not None:
        customers["cluster"] = assignments[best]
        order = customers.groupby("cluster")["total_spent"].mean().sort_values(ascending=False, kind="stable")
        names = {cluster: f"Segment {index + 1}" for index, cluster in enumerate(order.index)}
        customers["cluster_name"] = customers["cluster"].map(names)
    return Segments(customers, features, scores, best,
                    "distinct dated order IDs" if use_orders else "distinct purchase days", rejected_sizes, minimum_size)


def generate_dashboard_data(source):
    dataset = source if isinstance(source, SalesDataset) else load_sales(source)
    result = segment_customers(dataset)
    customers = result.customers
    returning = int(customers["purchase_count"].gt(1).sum())
    status = customers["status"].value_counts().reindex(["Recent", "30–90 days", "Over 90 days"], fill_value=0)
    first, second = customers["total_spent"].quantile([1 / 3, 2 / 3])
    low = customers["total_spent"].le(first)
    mid = customers["total_spent"].gt(first) & customers["total_spent"].le(second)
    weekend = int(customers["weekend_ratio"].gt(0.5).sum())
    groups = customers.groupby("cluster_name").agg(total_spent=("total_spent", "mean"),
                                                     purchase_count=("purchase_count", "mean"),
                                                     customer_id=("purchase_count", "size"))
    groups = groups.round({"total_spent": 2, "purchase_count": 1})
    return {
        "pie_chart": {"labels": groups.index.tolist(), "data": groups["customer_id"].tolist(), "colors": COLORS},
        "bar_chart": {"labels": groups.index.tolist(), "data": groups["total_spent"].tolist()},
        "analytics": {"retention": [len(customers) - returning, returning], "churn": status.tolist(),
                      "tiers": [int(low.sum()), int(mid.sum()), int((~low & ~mid).sum())],
                      "days": [len(customers) - weekend, weekend]},
        "table_data": groups.reset_index().to_dict("records"),
        "summary": {"total_customers": len(customers), "total_members": returning, "frequency_basis": result.order_basis},
        "quality": {"k": result.k, "silhouette": result.silhouette, "candidate_scores": result.scores},
    }
