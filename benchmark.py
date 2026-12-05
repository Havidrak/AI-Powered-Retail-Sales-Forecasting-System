"""Generate reproducible, local-only evidence from the supplied sales files."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import subprocess
import sys
from time import perf_counter

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
from sklearn.decomposition import PCA

from forecasting import MAX_HISTORY, MODELS, evaluate_forecast
from logic_customer import COLORS, FEATURES, segment_customers
from retail_data import DataError, prepare_sales, read_sales_sheets

FILES = ("cleaned_sales_data.xlsx", "retail_sales_dataset.csv", "Customer-Purchase-History.xlsx")
LABELS = ("Cleaned sales", "Retail sales CSV", "Purchase history")
COLOR = "#315cb5"
ACCENT = "#b96b12"


def peak_memory():
    if sys.platform == "win32":
        return psutil.Process().memory_info().peak_wset / (1024 ** 2)
    import resource
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (1024 ** 2) if sys.platform == "darwin" else peak / 1024


def run_case(path, output):
    start = perf_counter()
    raw = read_sales_sheets(path)
    read_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    dataset = prepare_sales(raw)
    daily = dataset.daily("revenue")
    preprocess_ms = (perf_counter() - start) * 1000
    start = perf_counter()
    forecast = evaluate_forecast(daily)
    evaluation_ms = (perf_counter() - start) * 1000
    seg_report = {"status": "unavailable", "reason": "Customer identifiers or qualifying purchases are unavailable."}
    peak_rss = peak_memory()
    try:
        start = perf_counter()
        segments = segment_customers(dataset)
        segment_ms = (perf_counter() - start) * 1000
        grouped = segments.customers.groupby("cluster_name")
        groups = grouped.agg(customers=("purchase_count", "size"), median_recency=("recency_days", "median"),
                             median_frequency=("purchase_count", "median"), median_spend=("total_spent", "median"))
        seg_report = {
            "status": "evaluated" if segments.k else "unavailable",
            "customers": len(segments.customers), "frequency_basis": segments.order_basis,
            "selected_k": segments.k, "silhouette": segments.silhouette,
            "candidate_scores": segments.scores, "groups": groups.reset_index().to_dict("records"),
            "segment_ms": segment_ms,
            "rejected_sizes": segments.rejected_sizes, "min_size": segments.min_size,
            "top_two_row_share": float(dataset.rows["customer"].value_counts().head(2).sum() / len(dataset.rows)),
        }
        peak_rss = peak_memory()
        if segments.k:
            seg_report["plot"] = f"{path.stem}_customer_segments.png"
            customer_figure(segments, groups, output / seg_report["plot"], LABELS[FILES.index(path.name)])
    except DataError as error:
        seg_report["reason"] = str(error)
    evaluation = [
        {"dataset": path.name, "target": "daily_revenue", "method": row["model"], "split": phase,
         "horizon_days": forecast.horizon_scored, "selected": row["model"] == forecast.method,
         "status": "ok" if row[phase] else row["status"], "failure": None if row[phase] else row["failure"],
         **(row[phase] or {})} for row in forecast.comparison for phase in ("validation", "test")
    ]
    holdout = [{"date": date.date().isoformat(), **row}
               for date, row in forecast.holdout.to_dict("index").items()]
    quality = {
        "sheets": dataset.profiles, "columns": dataset.columns, "rows_processed": len(dataset.rows),
        "date_start": daily.index[0].date().isoformat(), "date_end": daily.index[-1].date().isoformat(),
        "zero_recorded_days": len(daily) - dataset.rows["date"].nunique(),
        "products": int(dataset.rows["product"].nunique()), "categories": int(dataset.rows["category"].nunique()),
        "negative_revenue_rows": int(dataset.rows["revenue"].lt(0).sum()),
        "zero_revenue_rows": int(dataset.rows["revenue"].eq(0).sum()),
        "missing_quantity_rows": int(dataset.rows["quantity"].isna().sum()),
        "negative_quantity_rows": int(dataset.rows["quantity"].lt(0).sum()),
        "revenue": float(daily.sum()),
        "median_daily_revenue": float(daily.median()),
        "daily_revenue_p10": float(daily.quantile(.10)), "daily_revenue_p90": float(daily.quantile(.90)),
    }
    return {
        "performance": {"dataset": path.name, "status": "ok", "rows_input": sum(len(frame) for frame in raw.values()),
                        "input_columns": len(dataset.columns), "rows_processed": len(dataset.rows), "daily_points": len(daily),
                        "model_daily_points": min(MAX_HISTORY, len(daily)), "workbook_read_ms": read_ms,
                        "preprocessing_ms": preprocess_ms, "validation_holdout_and_refit_ms": evaluation_ms,
                        "final_training_ms": forecast.fit_ms, "final_prediction_ms": forecast.predict_ms,
                        "forecast_periods": len(forecast.values), "segmentation_ms": seg_report.get("segment_ms"),
                        "peak_process_rss_mib": peak_rss, "selected_model": forecast.method},
        "quality": quality, "segmentation": seg_report, "evaluation": evaluation, "holdout": holdout,
    }


def customer_figure(result, groups, path, name):
    projection = PCA(n_components=2).fit_transform(result.features)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.6), gridspec_kw={"width_ratios": [1.6, 1]}, layout="constrained")
    fig.suptitle(f"{name} · RFM customer segments", fontsize=17, fontweight="bold")
    for index, segment in enumerate(groups.index):
        mask = result.customers["cluster_name"].eq(segment).to_numpy()
        axes[0].scatter(*projection[mask].T, s=13, alpha=.62, label=segment, color=COLORS[index], linewidths=0)
    axes[0].legend(frameon=False, scatterpoints=1, fontsize=8)
    axes[0].set(xlabel="Principal component 1", ylabel="Principal component 2", title="Projection of standardized RFM features")
    positions = np.arange(len(groups))
    bars = axes[1].barh(positions, groups["customers"], color=COLORS[:len(groups)], height=.58)
    axes[1].set_yticks(positions, groups.index)
    axes[1].invert_yaxis()
    axes[1].bar_label(bars, padding=4)
    axes[1].margins(x=.20)
    axes[1].set(xlabel="Customer profiles", title=f"Segment size · Silhouette {result.silhouette:.3f}")
    style_axes(axes)
    fig.savefig(path, dpi=170, facecolor="white")
    plt.close(fig)


def style_axes(axes):
    for axis in np.asarray(axes).flat:
        axis.spines[["top", "right"]].set_visible(False)
        axis.set_axisbelow(True)
        axis.grid(color="#e5eaf2", linewidth=.8, alpha=.9)
        axis.tick_params(labelsize=9)


def model_figures(results, output):
    fig, axes = plt.subplots(1, len(results), figsize=(13, 4.4), layout="constrained", squeeze=False)
    fig.suptitle("Daily retail revenue · forecast validation and holdout", fontsize=17, fontweight="bold")
    for axis, result in zip(axes[0], results, strict=True):
        scores = {(row["method"], row["split"]): row.get("rmse", np.nan) for row in result["evaluation"]}
        index = np.arange(len(MODELS))
        for split, offset, color in (("validation", -.18, COLOR), ("test", .18, ACCENT)):
            axis.bar(index + offset, [scores.get((model, split), np.nan) for model in MODELS],
                     width=.32, label=split.title(), color=color)
        axis.set_xticks(index, ["Naive", "Seasonal\nnaive", "Random\nForest", "Exp.\nsmoothing"])
        axis.set(title=LABELS[FILES.index(result["performance"]["dataset"])], ylabel="RMSE (source currency/day)")
        axis.legend(loc="best", frameon=False, fontsize=8)
    style_axes(axes)
    fig.savefig(output / "model_comparison.png", dpi=180, facecolor="white")
    plt.close(fig)
    fig, axes = plt.subplots(len(results), 1, figsize=(10.5, 2.65 * len(results)), layout="constrained", squeeze=False)
    fig.suptitle("Actual versus predicted · final chronological holdouts", fontsize=17, fontweight="bold")
    for axis, result in zip(axes[:, 0], results, strict=True):
        holdout = result["holdout"]
        dates = [pd.Timestamp(point["date"]) for point in holdout]
        axis.plot(dates, [point["actual"] for point in holdout], color=COLOR, label="Actual", linewidth=2)
        axis.plot(dates, [point["predicted"] for point in holdout], color=ACCENT, label="Predicted", linestyle="--", linewidth=2)
        if dates:
            tick_positions = np.unique(np.linspace(0, len(dates) - 1, min(6, len(dates)), dtype=int))
            ticks = [dates[index] for index in tick_positions]
            axis.set_xticks(ticks, [date.strftime("%Y-%m-%d") for date in ticks])
        axis.set(title=f"{LABELS[FILES.index(result['performance']['dataset'])]} · {result['performance']['selected_model']}",
                 ylabel="Source currency/day")
        axis.legend(frameon=False, fontsize=8)
    style_axes(axes)
    fig.savefig(output / "holdout_forecasts.png", dpi=180, facecolor="white")
    plt.close(fig)


def write_csv(path, rows):
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def write_reports(results, output):
    quality_text = ["# Sales data quality", "",
        "Each supplied file was audited independently. Dimensions count data rows below the header. Missing cells count parser nulls. "
        "Exact duplicates are repeated complete rows within a worksheet. The monthly purchase-history sheets share the same schema "
        "and were pooled within their workbook after rejecting undated rows.", "",
        "| File | Sheets | Raw rows | Input columns | Missing cells | Exact duplicates | Clean dated rows |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    segmentation_text = ["# Customer segmentation", "",
        "RFM uses days since last recorded positive purchase, frequency of distinct dated order IDs (or purchase days when order IDs "
        "are incomplete), and observed positive spend. The reference is the day after the last sale in each file. K-Means uses "
        "standardized log-transformed features, capped at the 99.5th percentile for clustering only, seed 42, 20 initializations and candidates k=2–5. Each cluster must have "
        "at least five profiles and at least 1% of the eligible population, rounded up. The highest eligible silhouette selects the displayed k. "
        "The silhouette uses a fixed 2,000-profile sample when the population is larger. This is a descriptive internal score. Frequency can "
        "be constant when each customer has a single order. The chart uses PCA only for visualization.", ""]
    for result in results:
        perf, info = result["performance"], result["quality"]
        missing = sum(sheet["missing_cells"] for sheet in info["sheets"])
        duplicates = sum(sheet["duplicates"] for sheet in info["sheets"])
        quality_text.append(f"| {perf['dataset']} | {len(info['sheets'])} | {perf['rows_input']:,} | {perf['input_columns']} | {missing:,} | {duplicates:,} | {info['rows_processed']:,} |")
    for result in results:
        perf, info, seg = result["performance"], result["quality"], result["segmentation"]
        filename = perf["dataset"]
        quality_text += ["", f"## {filename}", "",
                         f"Dated sales span {info['date_start']} to {info['date_end']}. There are {perf['daily_points']} calendar days, "
                         f"including {info['zero_recorded_days']} days with no accepted rows. Recorded labels include "
                         f"{info['products']} products and {info['categories']} categories. The cleaned rows contain "
                         f"{info['negative_revenue_rows']} negative and {info['zero_revenue_rows']} zero revenue entries, and "
                         f"{info['missing_quantity_rows']} missing or invalid quantities. Median daily revenue was "
                         f"{info['median_daily_revenue']:,.2f}; the 10th–90th percentiles were "
                         f"{info['daily_revenue_p10']:,.2f} to {info['daily_revenue_p90']:,.2f} in source currency.", "",
                         "| Worksheet | Raw rows | Missing | Duplicates | Unusable date | Missing usable revenue | Accepted |",
                         "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
        field_counts = {}
        for sheet in info["sheets"]:
            quality_text.append(f"| {sheet['sheet'].strip()} | {sheet['rows']} | {sheet['missing_cells']} | {sheet['duplicates']} | {sheet['invalid_dates']} | {sheet['missing_revenue']} | {sheet['accepted']} |")
            for key, count in sheet["missing_by_column"].items():
                field_counts[key] = field_counts.get(key, 0) + count
        if field_counts:
            quality_text += ["", "Largest missing-field counts: " + ", ".join(f"`{key}` {count:,}"
                for key, count in sorted(field_counts.items(), key=lambda pair: -pair[1])[:8]) + "."]
        segmentation_text += ["", f"## {filename}", ""]
        if seg["status"] != "evaluated":
            segmentation_text.append(seg.get("reason", "Too few distinct or sufficiently populated profiles to evaluate clustering."))
            if seg.get("rejected_sizes"):
                sizes = ", ".join(f"k={k}: {size}" for k, size in seg["rejected_sizes"].items())
                segmentation_text.append(f"Minimum cluster size: {seg['min_size']}. Rejected candidates and their smallest groups: {sizes}.")
            continue
        segmentation_text += [f"Eligible customers: **{seg['customers']:,}**. Frequency uses {seg['frequency_basis']}. "
                              f"Selected **k={seg['selected_k']}**, silhouette **{seg['silhouette']:.3f}**.", "",
                              "Candidate scores: " + ", ".join(f"k={k}: {value:.3f}" for k, value in seg["candidate_scores"].items()) + ".", "",
                              f"The two most frequent recorded customer identifiers account for {seg['top_two_row_share']:.1%} of accepted sales rows. "
                              f"The minimum eligible cluster size was {seg['min_size']}. "
                              + ("Rejected candidates and their smallest groups: " + ", ".join(
                                  f"k={k}: {size}" for k, size in seg["rejected_sizes"].items()) + "." if seg["rejected_sizes"] else "All fitted clusters met the size rule."),
                              "",
                              "| Segment | Customers | Median age of last purchase (days) | Median frequency | Median spend |",
                              "| --- | ---: | ---: | ---: | ---: |"]
        for group in seg["groups"]:
            segmentation_text.append(f"| {group['cluster_name']} | {group['customers']} | {group['median_recency']:.1f} | {group['median_frequency']:.1f} | {group['median_spend']:,.2f} |")
        segmentation_text += ["", f"![Customer segment projection and counts]({seg['plot']})"]
    quality_text += ["", "## Cleaning and interpretation", "",
        "Explicit line totals take precedence over unit prices. Quantity × price fills missing totals only when both values exist. "
        "Negative revenue remains in net sales; stock demand uses nonnegative quantities. Rows lacking valid dates or amounts and "
        "within-sheet exact duplicates are excluded. Missing dates between the first and last observed days are treated as "
        "zero recorded revenue. Incomplete extracts and closed stores cannot be distinguished from zero sales. Source sheets "
        "do not provide a verified common currency for cross-file financial comparisons and were never pooled."]
    (output / "data_quality_report.md").write_text("\n".join(quality_text) + "\n", encoding="utf-8")
    (output / "customer_segmentation_report.md").write_text("\n".join(segmentation_text) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("uploads"))
    parser.add_argument("--out", type=Path, default=Path("reports"))
    parser.add_argument("--case", choices=FILES, help=argparse.SUPPRESS)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    if args.case:
        print(json.dumps(run_case(args.data / args.case, args.out), allow_nan=False))
        return
    results = []
    failures = []
    for filename in FILES:
        command = [sys.executable, "-m", "benchmark", "--case", filename, "--data", str(args.data), "--out", str(args.out)]
        try:
            result = subprocess.run(command, capture_output=True, text=True, check=True, timeout=180)
            results.append(json.loads(result.stdout))
            print(f"{filename}: completed", flush=True)
        except (ValueError, subprocess.SubprocessError) as error:
            stderr = (getattr(error, "stderr", None) or "").splitlines()
            failure = stderr[-1] if stderr else type(error).__name__
            failures.append({"dataset": filename, "status": "failed", "failure": failure})
            print(f"{filename}: {failure}", flush=True)
    write_csv(args.out / "performance_benchmark.csv", [result["performance"] for result in results] + failures)
    write_csv(args.out / "model_evaluation.csv", [row for result in results for row in result["evaluation"]])
    if results:
        model_figures(results, args.out)
        write_reports(results, args.out)
        write_csv(args.out / "holdout_predictions.csv",
                  [{"dataset": item["performance"]["dataset"], **row} for item in results for row in item["holdout"]])
    sys.exit(bool(failures))


if __name__ == "__main__":
    main()
