"""
EDIP Future Predictor V4
A defensible annual forecasting engine for EDIP.

Key design:
- Strict annual-series validation; refuses duplicates, dimensioned series and gaps.
- Rolling-origin, multi-step backtesting (not a single train/test split).
- Candidate models: Naive, Drift, Linear Trend, Theta, ETS, Damped ETS,
  and a small ARIMA order search.
- Statsmodels fits/tunes each candidate using ONLY the training portion
  available at each backtest origin. No tuning on the held-out future values.
- Model selection uses pooled MAE across multiple forecast origins and
  horizons up to five years.
- Reports MAE, RMSE, MAPE (when meaningful), MASE, skill vs Naive.
- Prediction intervals are approximate residual-bootstrap intervals and
  are explicitly labelled approximate.
- No future external drivers are fabricated. Multivariate forecasting
  requires aligned predictor histories and user-defined future scenarios.

Install:
    pip install numpy pandas statsmodels scipy

Database schema expected:
    indicators(indicator_id, indicator_name, domain, unit, frequency)
    observations(indicator_id, observation_date, value, dimensions_json)
"""

import os
import sqlite3
import warnings
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(
    BASE_DIR, "database", "edip_unified_final_candidate.db"
)

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.forecasting.theta import ThetaModel
    from statsmodels.tsa.arima.model import ARIMA
    STATSMODELS_AVAILABLE = True
except Exception:
    ExponentialSmoothing = ThetaModel = ARIMA = None
    STATSMODELS_AVAILABLE = False


class ForecastError(Exception):
    """Raised when an indicator is not safe to forecast."""


def _metrics(actual, predicted, insample):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    insample = np.asarray(insample, dtype=float)
    errors = actual - predicted

    mae = float(np.mean(np.abs(errors)))
    rmse = float(np.sqrt(np.mean(errors ** 2)))

    nonzero = np.abs(actual) > 1e-10
    mape = (
        float(np.mean(np.abs(errors[nonzero] / actual[nonzero])) * 100)
        if np.any(nonzero) else None
    )

    scale = float(np.mean(np.abs(np.diff(insample)))) if len(insample) > 1 else 0.0
    mase = float(mae / scale) if scale > 1e-12 else None

    return {
        "mae": mae,
        "rmse": rmse,
        "mape_pct": mape,
        "mase": mase,
        "backtest_points": int(len(actual))
    }


def _naive(y, h):
    return np.repeat(float(y[-1]), h)


def _drift(y, h):
    slope = (float(y[-1]) - float(y[0])) / max(1, len(y) - 1)
    return y[-1] + slope * np.arange(1, h + 1)


def _linear(y, h):
    x = np.arange(len(y), dtype=float)
    xf = np.arange(len(y), len(y) + h, dtype=float)
    slope, intercept = np.polyfit(x - x.mean(), y, 1)
    return intercept + slope * (xf - x.mean())


def _fit_predict(model_name, train, horizon, final=False):
    """Fit one model using only train and forecast horizon observations."""
    train = np.asarray(train, dtype=float)
    if model_name == "Naive":
        return _naive(train, horizon), {"method": "last observation"}

    if model_name == "Drift":
        return _drift(train, horizon), {"method": "average historical change"}

    if model_name == "Linear Trend":
        return _linear(train, horizon), {"method": "least-squares linear trend"}

    if not STATSMODELS_AVAILABLE:
        raise ForecastError(
            "Install required forecasting dependencies: "
            "pip install numpy pandas statsmodels scipy"
        )

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")

        if model_name == "Theta":
            fit = ThetaModel(train, period=1).fit()
            pred = np.asarray(fit.forecast(horizon), dtype=float)
            return pred, {"method": "ThetaModel"}

        if model_name in ("ETS", "Damped ETS"):
            trend = "add"
            damped = model_name == "Damped ETS"
            fit = ExponentialSmoothing(
                train,
                trend=trend,
                damped_trend=damped,
                seasonal=None,
                initialization_method="estimated"
            ).fit(optimized=True, use_brute=True)
            pred = np.asarray(fit.forecast(horizon), dtype=float)
            return pred, {
                "method": "ExponentialSmoothing",
                "smoothing_level": float(fit.params.get("smoothing_level", np.nan)),
                "smoothing_trend": float(fit.params.get("smoothing_trend", np.nan)),
                "damping_trend": float(fit.params.get("damping_trend", np.nan))
            }

        if model_name.startswith("ARIMA"):
            order = tuple(model_name.split(":")[1].split(","))
            order = tuple(int(x) for x in order)
            fit = ARIMA(
                train,
                order=order,
                trend="c" if order[1] == 0 else "t",
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit()
            pred = np.asarray(fit.forecast(steps=horizon), dtype=float)
            return pred, {"method": "ARIMA", "order": order}

    raise ForecastError(f"Unknown forecasting model: {model_name}")


def _candidate_models(n):
    candidates = ["Naive", "Drift", "Linear Trend"]
    if STATSMODELS_AVAILABLE:
        candidates += ["Theta", "ETS", "Damped ETS"]
        # Keep the order search intentionally compact for annual datasets.
        candidates += [
            "ARIMA:0,1,0", "ARIMA:1,0,0", "ARIMA:0,0,1",
            "ARIMA:1,1,0", "ARIMA:0,1,1", "ARIMA:1,1,1",
            "ARIMA:2,1,0", "ARIMA:0,1,2"
        ]
        if n >= 25:
            candidates += ["ARIMA:2,0,0", "ARIMA:0,0,2"]
    return candidates


def _rolling_backtest(years, values, max_horizon=5):
    n = len(values)
    min_train = max(12, int(n * 0.60))
    first_origin = max(min_train - 1, n - 9)
    origins = list(range(first_origin, n - 1))

    if len(origins) < 3:
        raise ForecastError(
            "Not enough history for robust rolling backtesting. "
            "At least 15 annual observations are required."
        )

    candidates = _candidate_models(n)
    results = {}

    for name in candidates:
        actual_all, predicted_all, training_scales = [], [], []
        failures = 0

        for origin in origins:
            train = values[:origin + 1]
            horizon = min(max_horizon, n - origin - 1)
            if horizon <= 0:
                continue
            try:
                prediction, _ = _fit_predict(name, train, horizon)
                if len(prediction) != horizon or not np.all(np.isfinite(prediction)):
                    failures += 1
                    continue
                actual_all.extend(values[origin + 1:origin + 1 + horizon].tolist())
                predicted_all.extend(prediction.tolist())
                training_scales.extend(train.tolist())
            except Exception:
                failures += 1

        if len(actual_all) >= 5:
            results[name] = _metrics(actual_all, predicted_all, training_scales)
            results[name]["failed_origins"] = failures

    if not results:
        raise ForecastError("All candidate models failed during backtesting.")

    # MAE is the primary selection metric. Tie-break with RMSE.
    winner = min(results, key=lambda m: (results[m]["mae"], results[m]["rmse"]))
    return winner, results, origins


def _load_series(indicator_id, db_path):
    if not os.path.exists(db_path):
        raise ForecastError(f"Database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        indicator = conn.execute(
            """SELECT indicator_id, indicator_name, domain, unit, frequency
               FROM indicators WHERE indicator_id = ?""",
            (int(indicator_id),)
        ).fetchone()
        if indicator is None:
            raise ForecastError("Indicator not found in the database.")

        rows = conn.execute(
            """SELECT observation_date, value, dimensions_json
               FROM observations
               WHERE indicator_id = ?
               ORDER BY observation_date""",
            (int(indicator_id),)
        ).fetchall()
    finally:
        conn.close()

    frequency = (indicator["frequency"] or "").strip().lower()
    if frequency not in ("annual", "yearly", "unknown", ""):
        raise ForecastError(
            f"Only annual indicators are supported in this version. "
            f"Database frequency: {indicator['frequency']}."
        )

    by_year = {}
    for row in rows:
        try:
            year = int(str(row["observation_date"]).strip()[:4])
            value = float(row["value"])
        except (ValueError, TypeError):
            continue
        if not np.isfinite(value):
            continue

        dimensions = (row["dimensions_json"] or "{}").strip()
        if dimensions not in ("", "{}"):
            raise ForecastError(
                "This indicator has dimensional sub-series. "
                "A dimension must be selected before forecasting."
            )
        by_year.setdefault(year, []).append(value)

    duplicates = [year for year, values_for_year in by_year.items()
                  if len(values_for_year) > 1]
    if duplicates:
        raise ForecastError(
            "Duplicate observations were found for years: "
            + ", ".join(map(str, duplicates[:10]))
        )

    years = np.array(sorted(by_year), dtype=int)
    values = np.array([by_year[y][0] for y in years], dtype=float)

    if len(values) < 15:
        raise ForecastError(
            f"Only {len(values)} valid observations found; at least 15 are required."
        )
    if np.any(np.diff(years) != 1):
        missing = sorted(set(range(int(years[0]), int(years[-1]) + 1)) - set(years))
        raise ForecastError(
            "Missing annual observations detected: "
            + ", ".join(map(str, missing[:12]))
        )

    return indicator, years, values


def get_forecast(indicator_id, target_year, db_path=DEFAULT_DB_PATH):
    """
    Forecast one annual EDIP indicator.

    Returns history, selected model, model comparison, forecast path,
    approximate 90% intervals and methodological warnings.
    """
    target_year = int(target_year)
    if not 1901 <= target_year <= 2100:
        raise ForecastError("Target year must be between 1901 and 2100.")

    indicator, years, values = _load_series(indicator_id, db_path)
    last_year = int(years[-1])

    if target_year <= last_year:
        raise ForecastError(
            f"Target year must be later than the last observed year ({last_year})."
        )

    horizon = target_year - last_year
    winner, comparison, origins = _rolling_backtest(years, values)

    predictions, model_details = _fit_predict(winner, values, horizon)

    # Approximate residual-bootstrap interval based on out-of-sample errors
    # from the selected model's rolling-origin backtests.
    # Recreate selected-model errors to avoid pretending these are formal CIs.
    actuals, preds = [], []
    for origin in origins:
        train = values[:origin + 1]
        h = min(5, len(values) - origin - 1)
        try:
            fold_pred, _ = _fit_predict(winner, train, h)
            actuals.extend(values[origin + 1:origin + 1 + h].tolist())
            preds.extend(fold_pred.tolist())
        except Exception:
            continue

    residuals = np.asarray(actuals, dtype=float) - np.asarray(preds, dtype=float)
    if len(residuals) >= 5:
        rng = np.random.default_rng(42)
        simulations = np.zeros((2000, horizon), dtype=float)
        for sim in range(simulations.shape[0]):
            sampled = rng.choice(residuals, size=horizon, replace=True)
            simulations[sim] = predictions + np.cumsum(sampled)
        lower = np.quantile(simulations, 0.05, axis=0)
        upper = np.quantile(simulations, 0.95, axis=0)
        interval_method = "Residual bootstrap with cumulative errors; approximate 90% interval"
    else:
        scale = comparison[winner]["rmse"]
        steps = np.sqrt(np.arange(1, horizon + 1))
        lower = predictions - 1.645 * scale * steps
        upper = predictions + 1.645 * scale * steps
        interval_method = "RMSE-based approximation; limited backtest residuals"

    forecast_rows = []
    for i, year in enumerate(range(last_year + 1, target_year + 1)):
        forecast_rows.append({
            "year": int(year),
            "predicted": float(predictions[i]),
            "lower_90_approx": float(lower[i]),
            "upper_90_approx": float(upper[i])
        })

    return {
        "indicator": {
            "id": int(indicator["indicator_id"]),
            "name": indicator["indicator_name"],
            "domain": indicator["domain"],
            "unit": indicator["unit"],
            "frequency": indicator["frequency"]
        },
        "history": [
            {"year": int(y), "value": float(v)}
            for y, v in zip(years, values)
        ],
        "forecast": forecast_rows,
        "selected_model": winner,
        "selected_model_details": model_details,
        "model_comparison": comparison,
        "backtesting": {
            "method": "Rolling-origin multi-step backtesting",
            "forecast_horizon_per_origin": 5,
            "origins": len(origins),
            "selection_metric": "MAE, RMSE tie-break"
        },
        "interval_method": interval_method,
        "statsmodels_available": STATSMODELS_AVAILABLE,
        "warnings": [
            "Forecasts are estimates, not guaranteed future outcomes.",
            "Approximate intervals are empirical and are not formal confidence guarantees.",
            "Long-range forecasts become less reliable as the horizon increases.",
            "Model selection is based on historical performance; structural breaks can invalidate patterns.",
            "This version is univariate. Multivariate forecasts require aligned predictor data and explicit future scenarios."
        ]
    }
