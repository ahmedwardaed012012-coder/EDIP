"""
EDIP Prediction Engine
======================
First integrated forecasting engine for EDIP annual indicators.

What it does:
- Loads one clean annual indicator from the EDIP SQLite database.
- Rejects duplicate-year, dimensioned, or discontinuous series.
- Compares Naive, Drift, Linear Trend, Ridge-lag, ETS, and small ARIMA models.
- Selects the model using rolling-origin multi-step backtesting.
- Returns historical values, forecast values, approximate uncertainty bands,
  evaluation metrics, and chart-ready data.

Install:
    pip install numpy pandas scikit-learn statsmodels

Example:
    from prediction_engine import predict_indicator
    result = predict_indicator(47, 2030)
    print(result["selected_model"])
    print(result["forecast"])

Run directly:
    python prediction_engine.py --indicator-id 47 --target-year 2030
"""

import os
import sqlite3
import argparse
import warnings
import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(
    BASE_DIR, "database", "edip_unified_final_candidate.db"
)

try:
    from statsmodels.tsa.holtwinters import ExponentialSmoothing
    from statsmodels.tsa.arima.model import ARIMA
    STATSMODELS_AVAILABLE = True
except Exception:
    ExponentialSmoothing = None
    ARIMA = None
    STATSMODELS_AVAILABLE = False

try:
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    from sklearn.linear_model import Ridge
    SKLEARN_AVAILABLE = True
except Exception:
    Pipeline = StandardScaler = Ridge = None
    SKLEARN_AVAILABLE = False


class PredictionError(Exception):
    pass


def _metrics(actual, predicted):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    error = actual - predicted
    mae = float(np.mean(np.abs(error)))
    rmse = float(np.sqrt(np.mean(error ** 2)))
    mask = np.abs(actual) > 1e-10
    mape = (
        float(np.mean(np.abs(error[mask] / actual[mask])) * 100)
        if np.any(mask) else None
    )
    return {"mae": mae, "rmse": rmse, "mape_pct": mape,
            "backtest_points": int(len(actual))}


def _load_indicator(indicator_id, db_path):
    if not os.path.isfile(db_path):
        raise PredictionError(f"Database file not found: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        meta = conn.execute(
            """SELECT indicator_id, indicator_name, domain, unit, frequency
               FROM indicators WHERE indicator_id = ?""",
            (int(indicator_id),)
        ).fetchone()
        if meta is None:
            raise PredictionError(f"Indicator ID {indicator_id} was not found.")

        rows = conn.execute(
            """SELECT observation_date, value, dimensions_json
               FROM observations WHERE indicator_id = ?
               ORDER BY observation_date""",
            (int(indicator_id),)
        ).fetchall()
    finally:
        conn.close()

    frequency = (meta["frequency"] or "").strip().lower()
    if frequency not in ("annual", "yearly", "unknown", ""):
        raise PredictionError(
            f"Only annual indicators are supported currently. "
            f"Detected frequency: {meta['frequency']}."
        )

    by_year = {}
    for row in rows:
        dims = (row["dimensions_json"] or "{}").strip()
        if dims not in ("", "{}"):
            raise PredictionError(
                "This indicator has dimensions/sub-series. "
                "Select one dimension before forecasting."
            )
        try:
            year = int(str(row["observation_date"]).strip()[:4])
            value = float(row["value"])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        by_year.setdefault(year, []).append(value)

    duplicates = [year for year, vals in by_year.items() if len(vals) > 1]
    if duplicates:
        raise PredictionError(
            "Duplicate observations found for year(s): "
            + ", ".join(map(str, duplicates[:10]))
        )

    years = np.array(sorted(by_year), dtype=int)
    values = np.array([by_year[y][0] for y in years], dtype=float)

    if len(values) < 15:
        raise PredictionError(
            f"Only {len(values)} annual observations found; at least 15 are required."
        )
    if np.any(np.diff(years) != 1):
        missing = sorted(set(range(int(years[0]), int(years[-1]) + 1)) - set(years))
        raise PredictionError(
            "Annual series has missing years: " + ", ".join(map(str, missing[:12]))
        )

    return dict(meta), years, values


def _ridge_forecast(y, horizon, lag_count=3):
    if not SKLEARN_AVAILABLE:
        raise PredictionError("scikit-learn is required for Ridge forecasting.")

    y = np.asarray(y, dtype=float)
    if len(y) <= lag_count + 5:
        raise PredictionError("Not enough observations for Ridge lag model.")

    X, target = [], []
    for i in range(lag_count, len(y)):
        X.append([y[i - lag] for lag in range(1, lag_count + 1)])
        target.append(y[i])

    model = Pipeline([
        ("scale", StandardScaler()),
        ("ridge", Ridge(alpha=10.0))
    ])
    model.fit(np.asarray(X), np.asarray(target))

    history = list(y)
    predictions = []
    for _ in range(horizon):
        row = np.asarray([[history[-lag] for lag in range(1, lag_count + 1)]])
        pred = float(model.predict(row)[0])
        predictions.append(pred)
        history.append(pred)
    return np.asarray(predictions, dtype=float)


def _forecast_model(name, train, horizon):
    train = np.asarray(train, dtype=float)

    if name == "Naive":
        return np.repeat(float(train[-1]), horizon)

    if name == "Drift":
        slope = (train[-1] - train[0]) / max(1, len(train) - 1)
        return train[-1] + slope * np.arange(1, horizon + 1)

    if name == "Linear Trend":
        x = np.arange(len(train), dtype=float)
        xf = np.arange(len(train), len(train) + horizon, dtype=float)
        slope, intercept = np.polyfit(x - x.mean(), train, 1)
        return intercept + slope * (xf - x.mean())

    if name == "Ridge Lag":
        return _ridge_forecast(train, horizon)

    if name == "ETS":
        if not STATSMODELS_AVAILABLE:
            raise PredictionError("statsmodels is not installed.")
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ExponentialSmoothing(
                train, trend="add", seasonal=None,
                initialization_method="estimated"
            ).fit(optimized=True)
            return np.asarray(fit.forecast(horizon), dtype=float)

    if name.startswith("ARIMA"):
        if not STATSMODELS_AVAILABLE:
            raise PredictionError("statsmodels is not installed.")
        order = tuple(int(v) for v in name.split(":")[1].split(","))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            fit = ARIMA(
                train, order=order,
                enforce_stationarity=False,
                enforce_invertibility=False
            ).fit()
            return np.asarray(fit.forecast(steps=horizon), dtype=float)

    raise PredictionError(f"Unknown model: {name}")


def _candidate_models():
    names = ["Naive", "Drift", "Linear Trend"]
    if SKLEARN_AVAILABLE:
        names.append("Ridge Lag")
    if STATSMODELS_AVAILABLE:
        names += ["ETS", "ARIMA:0,1,0", "ARIMA:1,1,0",
                  "ARIMA:0,1,1", "ARIMA:1,1,1"]
    return names


def _backtest(years, values, max_horizon=5):
    n = len(values)
    min_train = max(10, int(n * 0.60))
    first_origin = max(min_train - 1, n - 8)
    origins = list(range(first_origin, n - 1))

    if len(origins) < 3:
        raise PredictionError("Not enough historical data for rolling backtesting.")

    scores = {}
    residuals_by_model = {}

    for name in _candidate_models():
        actuals, predictions = [], []
        failures = 0

        for origin in origins:
            train = values[:origin + 1]
            horizon = min(max_horizon, n - origin - 1)
            try:
                pred = _forecast_model(name, train, horizon)
                if len(pred) != horizon or not np.all(np.isfinite(pred)):
                    failures += 1
                    continue
                actuals.extend(values[origin + 1:origin + 1 + horizon].tolist())
                predictions.extend(pred.tolist())
            except Exception:
                failures += 1

        if len(actuals) >= 5:
            scores[name] = _metrics(actuals, predictions)
            scores[name]["failed_origins"] = failures
            residuals_by_model[name] = (
                np.asarray(actuals, dtype=float) -
                np.asarray(predictions, dtype=float)
            )

    if not scores:
        raise PredictionError("No forecasting model completed backtesting.")

    winner = min(scores, key=lambda model: (scores[model]["mae"], scores[model]["rmse"]))
    return winner, scores, residuals_by_model[winner], len(origins)


def predict_indicator(indicator_id, target_year, db_path=DEFAULT_DB_PATH):
    target_year = int(target_year)
    if target_year < 1901 or target_year > 2100:
        raise PredictionError("Target year must be between 1901 and 2100.")

    meta, years, values = _load_indicator(indicator_id, db_path)
    last_year = int(years[-1])
    if target_year <= last_year:
        raise PredictionError(
            f"Target year must be later than the latest observation ({last_year})."
        )

    winner, scores, residuals, origin_count = _backtest(years, values)
    horizon = target_year - last_year
    predictions = _forecast_model(winner, values, horizon)

    # Empirical bootstrap band; approximate, not a formal confidence interval.
    rng = np.random.default_rng(42)
    if len(residuals) >= 5:
        simulations = np.zeros((1500, horizon), dtype=float)
        for i in range(len(simulations)):
            sampled_errors = rng.choice(residuals, size=horizon, replace=True)
            simulations[i] = predictions + np.cumsum(sampled_errors)
        lower = np.quantile(simulations, 0.05, axis=0)
        upper = np.quantile(simulations, 0.95, axis=0)
        interval_method = "Approximate 90% residual-bootstrap interval"
    else:
        margin = scores[winner]["rmse"] * 1.645 * np.sqrt(
            np.arange(1, horizon + 1)
        )
        lower, upper = predictions - margin, predictions + margin
        interval_method = "Approximate RMSE-based interval"

    history = [
        {"year": int(y), "value": float(v)}
        for y, v in zip(years, values)
    ]
    forecast = []
    for i, year in enumerate(range(last_year + 1, target_year + 1)):
        forecast.append({
            "year": int(year),
            "predicted": float(predictions[i]),
            "lower_90_approx": float(lower[i]),
            "upper_90_approx": float(upper[i])
        })

    chart = {
        "historical_labels": [int(y) for y in years],
        "historical_values": [float(v) for v in values],
        "forecast_labels": [int(x["year"]) for x in forecast],
        "forecast_values": [float(x["predicted"]) for x in forecast],
        "lower_bound": [float(x["lower_90_approx"]) for x in forecast],
        "upper_bound": [float(x["upper_90_approx"]) for x in forecast]
    }

    return {
        "indicator": {
            "id": int(meta["indicator_id"]),
            "name": meta["indicator_name"],
            "domain": meta["domain"],
            "unit": meta["unit"],
            "frequency": meta["frequency"]
        },
        "last_observed_year": last_year,
        "selected_model": winner,
        "model_comparison": scores,
        "backtesting": {
            "method": "Rolling-origin multi-step backtesting",
            "origins": origin_count,
            "max_horizon_per_origin": 5
        },
        "history": history,
        "forecast": forecast,
        "chart": chart,
        "interval_method": interval_method,
        "warnings": [
            "Forecasts are estimates, not guaranteed outcomes.",
            "Uncertainty generally increases with forecast horizon.",
            "Approximate intervals are not formal statistical confidence guarantees.",
            "This first integrated engine is univariate; multivariate predictors will be added after their future values and availability are handled."
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indicator-id", type=int, default=47)
    parser.add_argument("--target-year", type=int, default=2030)
    parser.add_argument("--db", default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    result = predict_indicator(args.indicator_id, args.target_year, args.db)

    print("\n===== EDIP PREDICTION ENGINE =====")
    print("Indicator:", result["indicator"]["name"])
    print("Domain:", result["indicator"]["domain"])
    print("Last observed year:", result["last_observed_year"])
    print("Selected model:", result["selected_model"])
    print("\nMODEL COMPARISON")
    for name, scores in result["model_comparison"].items():
        print(name, scores)
    print("\nFORECAST")
    for row in result["forecast"]:
        print(row)
    print("\nChart-ready data generated successfully.")


if __name__ == "__main__":
    main()
