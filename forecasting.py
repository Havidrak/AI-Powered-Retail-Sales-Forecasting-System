"""Chronological model selection and forecasts for regularly spaced daily sales."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
import logging
from time import perf_counter
from warnings import catch_warnings, simplefilter

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from statsmodels.tools.sm_exceptions import ConvergenceWarning
from statsmodels.tsa.holtwinters import ExponentialSmoothing

LOGGER = logging.getLogger(__name__)
MODELS = ("Naive", "Seasonal naive", "Random Forest", "Exponential smoothing")
WEEK = 7
MIN_TRAIN = 28
MAX_HISTORY = 730
Metrics = dict[str, float | int | None]
Predictor = Callable[[int], np.ndarray]
MODEL_ERRORS = (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError, ConvergenceWarning)


@dataclass
class Forecast:
    method: str
    values: pd.Series
    horizon_scored: int
    comparison: list[dict]
    holdout: pd.DataFrame
    fit_ms: float
    predict_ms: float

    @property
    def test_metrics(self) -> Metrics:
        return next((row["test"] for row in self.comparison if row["model"] == self.method and row["test"]), {})


def metrics(actual: Sequence[float], predicted: Sequence[float]) -> Metrics:
    actual_values, estimates = np.array(actual, dtype=float), np.array(predicted, dtype=float)
    if actual_values.shape != estimates.shape or not actual_values.size:
        raise ValueError("Score equal, non-empty actual and predicted vectors.")
    difference = np.abs(estimates - actual_values)
    absolute_actual = np.abs(actual_values)
    nonzero = absolute_actual > 0
    symmetric_denominator = absolute_actual + np.abs(estimates)
    symmetric = np.divide(200 * difference, symmetric_denominator,
                          out=np.zeros_like(difference), where=symmetric_denominator != 0)
    return {
        "rmse": float(np.sqrt(np.mean(difference ** 2))),
        "mae": float(difference.mean()),
        "mape": float(100 * np.mean(difference[nonzero] / absolute_actual[nonzero])) if nonzero.any() else None,
        "smape": float(symmetric.mean()),
        "wape": float(100 * difference.sum() / absolute_actual.sum()) if nonzero.any() else None,
        "observations": len(actual_values),
        "mape_observations": int(nonzero.sum()),
    }


def fit_model(name: str, history: np.ndarray, first_weekday: int) -> Predictor:
    if name == "Naive":
        return lambda periods: np.full(periods, history[-1])
    if name == "Seasonal naive":
        return lambda periods: np.resize(history[-WEEK:], periods)
    if name == "Exponential smoothing":
        with catch_warnings():
            simplefilter("error", ConvergenceWarning)
            fitted = ExponentialSmoothing(history, trend="add", damped_trend=True,
                                          initialization_method="estimated").fit()
        return fitted.forecast
    if name != "Random Forest":
        raise ValueError("Unknown forecasting method.")

    # Seven lagged daily totals and deterministic weekday features are known at
    # the forecast origin. Each future lag is populated only by earlier predictions.
    windows = np.lib.stride_tricks.sliding_window_view(history, WEEK + 1)
    weekday = (first_weekday + np.arange(WEEK, len(history))) % WEEK
    week_features = np.column_stack((np.sin(2 * np.pi * weekday / WEEK), np.cos(2 * np.pi * weekday / WEEK)))
    model = RandomForestRegressor(n_estimators=64, max_depth=10, min_samples_leaf=3, random_state=42, n_jobs=1)
    model.fit(np.column_stack((windows[:, :-1], week_features)), windows[:, -1])

    def recursive(periods: int) -> np.ndarray:
        window = history[-WEEK:]
        predictions = []
        for step in range(periods):
            angle = 2 * np.pi * (first_weekday + len(history) + step) / WEEK
            value = float(model.predict(np.array([*window, np.sin(angle), np.cos(angle)]).reshape(1, -1))[0])
            predictions.append(value)
            window = np.append(window[1:], value)
        return np.array(predictions)

    return recursive


def run_model(name: str, history: np.ndarray, first_weekday: int, steps: int) -> tuple[np.ndarray, float, float]:
    clock = perf_counter()
    fitted = fit_model(name, history, first_weekday)
    fit_ms = (perf_counter() - clock) * 1000
    clock = perf_counter()
    estimate = np.asarray(fitted(steps), dtype=float)
    predict_ms = (perf_counter() - clock) * 1000
    if len(estimate) != steps or not np.isfinite(estimate).all():
        raise ValueError("Model produced invalid forecasts.")
    return estimate, fit_ms, predict_ms


def evaluate_forecast(series: pd.Series, periods: int = 90, validation_horizon: int = 30) -> Forecast:
    if series.empty or periods < 1 or validation_horizon < 1:
        raise ValueError("Forecasting requires a nonempty series and positive periods.")
    series = series.tail(MAX_HISTORY)
    values = series.to_numpy(dtype=float)
    first_weekday = series.index[0].weekday()
    horizon = max(0, min(validation_horizon, (len(values) - MIN_TRAIN) // 4))
    table = []
    holdout = pd.DataFrame(columns=["actual", "predicted"])
    if not horizon:
        selected = "Naive"
    else:
        test_start = len(values) - horizon
        origins = [test_start - horizon * fold for fold in (3, 2, 1)]
        targets = np.concatenate([values[origin:origin + horizon] for origin in origins])
        for name in MODELS:
            row = {"model": name, "validation": None, "test": None, "status": "ok", "failure": None}
            try:
                folds = [run_model(name, values[:origin], first_weekday, horizon) for origin in origins]
                row["validation"] = {**metrics(targets, np.concatenate([fold[0] for fold in folds])),
                                     "fit_ms": sum(fold[1] for fold in folds),
                                     "predict_ms": sum(fold[2] for fold in folds)}
            except MODEL_ERRORS as error:
                row.update(status="validation_failed", failure=type(error).__name__)
                LOGGER.info("Candidate %s rejected for validation: %s", name, type(error).__name__)
            table.append(row)
        ranked = sorted((row for row in table if row["validation"]), key=lambda row: row["validation"]["rmse"])
        selected = ranked[0]["model"]
        for row in ranked:
            try:
                forecast, fit_ms, predict_ms = run_model(row["model"], values[:test_start], first_weekday, horizon)
                row["test"] = {**metrics(values[test_start:], forecast), "fit_ms": fit_ms, "predict_ms": predict_ms}
                if row["model"] == selected:
                    holdout = pd.DataFrame({"actual": values[test_start:], "predicted": forecast}, index=series.index[test_start:])
            except MODEL_ERRORS as error:
                row.update(status="holdout_failed", failure=type(error).__name__)

    try:
        estimates, fit_ms, predict_ms = run_model(selected, values, first_weekday, periods)
    except MODEL_ERRORS as error:
        LOGGER.warning("Production refit failed for %s: %s", selected, type(error).__name__)
        # A fallback deployment never inherits the selected candidate's chart.
        selected = "Naive"
        estimates, fit_ms, predict_ms = run_model(selected, values, first_weekday, periods)
        holdout = pd.DataFrame(columns=["actual", "predicted"])
    future = pd.date_range(series.index[-1] + pd.Timedelta(days=1), periods=periods, freq="D")
    return Forecast(selected, pd.Series(estimates, index=future), horizon, table, holdout, fit_ms, predict_ms)
