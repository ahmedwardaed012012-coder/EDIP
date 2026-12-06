"""
EDIP Feature Engineering
------------------------
Builds leakage-aware supervised learning datasets from EDIP annual indicators.

Default target: indicator_id=47 (Gross Domestic Product).
Only PAST values are used as predictors:
  - target lags: t-1, t-2, t-3
  - optional external indicator lags: t-1, t-2
  - rolling means calculated from values available through t-1

The script deliberately does NOT auto-select predictors using full-sample
correlations. Choose predictor IDs only after domain review and later validate
their usefulness inside rolling-origin backtests.

Run from D:\\Project:
    python EDIP/feature_engineering.py --target-id 47

With explicitly selected predictor IDs:
    python EDIP/feature_engineering.py --target-id 47 --predictor-ids 50 51 52

Output:
    EDIP/feature_datasets/target_47_features.csv
    EDIP/feature_datasets/target_47_feature_report.txt
"""

import os
import sqlite3
import argparse
from collections import defaultdict

import numpy as np
import pandas as pd

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(
    BASE_DIR, "database", "edip_unified_final_candidate.db"
)
OUTPUT_DIR = os.path.join(BASE_DIR, "feature_datasets")


class FeatureEngineeringError(Exception):
    pass


def read_indicator(conn, indicator_id):
    meta = conn.execute(
        """SELECT indicator_id, indicator_name, domain, unit, frequency
           FROM indicators WHERE indicator_id = ?""",
        (int(indicator_id),)
    ).fetchone()

    if meta is None:
        raise FeatureEngineeringError(
            f"Indicator ID {indicator_id} does not exist."
        )

    frequency = (meta["frequency"] or "").strip().lower()
    if frequency not in ("annual", "yearly", "unknown", ""):
        raise FeatureEngineeringError(
            f"{meta['indicator_name']} is not an annual indicator "
            f"(frequency={meta['frequency']})."
        )

    rows = conn.execute(
        """SELECT observation_date, value, dimensions_json
           FROM observations
           WHERE indicator_id = ?
           ORDER BY observation_date""",
        (int(indicator_id),)
    ).fetchall()

    by_year = defaultdict(list)
    for row in rows:
        dimensions = (row["dimensions_json"] or "{}").strip()
        if dimensions not in ("", "{}"):
            raise FeatureEngineeringError(
                f"{meta['indicator_name']} contains dimensional sub-series. "
                "Separate the dimension before feature engineering."
            )

        try:
            year = int(str(row["observation_date"]).strip()[:4])
            value = float(row["value"])
        except (ValueError, TypeError):
            continue

        if np.isfinite(value):
            by_year[year].append(value)

    duplicates = [year for year, vals in by_year.items() if len(vals) > 1]
    if duplicates:
        raise FeatureEngineeringError(
            f"{meta['indicator_name']} has duplicate observations in "
            f"years: {duplicates[:10]}"
        )

    values = {year: vals[0] for year, vals in by_year.items()}
    if len(values) < 12:
        raise FeatureEngineeringError(
            f"{meta['indicator_name']} has fewer than 12 valid annual observations."
        )

    return dict(meta), values


def build_features(target_id, predictor_ids, db_path=DEFAULT_DB_PATH):
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"Database not found: {db_path}")

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row

    try:
        target_meta, target_values = read_indicator(conn, target_id)

        predictor_data = {}
        predictor_meta = {}
        for predictor_id in predictor_ids:
            if int(predictor_id) == int(target_id):
                continue
            meta, values = read_indicator(conn, predictor_id)
            predictor_data[int(predictor_id)] = values
            predictor_meta[int(predictor_id)] = meta
    finally:
        conn.close()

    all_series = {int(target_id): target_values, **predictor_data}
    common_years = sorted(set.intersection(
        *(set(values.keys()) for values in all_series.values())
    ))

    if len(common_years) < 15:
        raise FeatureEngineeringError(
            "The target and selected predictors share fewer than 15 years. "
            "Choose predictors with more overlapping annual history."
        )

    # Strictly continuous common timeline; don't interpolate missing values.
    if any(b - a != 1 for a, b in zip(common_years, common_years[1:])):
        raise FeatureEngineeringError(
            "The common target/predictor timeline has missing years. "
            "Choose a cleaner predictor set; this script does not fabricate data."
        )

    frame = pd.DataFrame({"year": common_years})
    frame["target"] = [target_values[y] for y in common_years]

    # Target autoregressive features.
    for lag in (1, 2, 3):
        frame[f"target_lag_{lag}"] = frame["target"].shift(lag)

    # Past-only rolling means: shift first, then roll.
    frame["target_rolling_mean_3"] = (
        frame["target"].shift(1).rolling(window=3, min_periods=3).mean()
    )
    frame["target_rolling_mean_5"] = (
        frame["target"].shift(1).rolling(window=5, min_periods=5).mean()
    )

    # External predictors are lagged so year-t target never uses year-t values.
    for predictor_id, values in predictor_data.items():
        name = predictor_meta[predictor_id]["indicator_name"]
        safe_name = "".join(
            ch.lower() if ch.isalnum() else "_"
            for ch in str(name)
        ).strip("_")
        safe_name = safe_name[:35] or f"indicator_{predictor_id}"

        col = f"ind_{predictor_id}_{safe_name}"
        frame[col] = [values[y] for y in common_years]
        frame[f"{col}_lag_1"] = frame[col].shift(1)
        frame[f"{col}_lag_2"] = frame[col].shift(2)
        frame.drop(columns=[col], inplace=True)

    # The target at year t is predicted only from information available by t-1.
    frame = frame.replace([np.inf, -np.inf], np.nan)
    original_rows = len(frame)
    frame = frame.dropna().reset_index(drop=True)

    if len(frame) < 10:
        raise FeatureEngineeringError(
            f"Only {len(frame)} training rows remain after lag creation. "
            "Reduce predictors or lag depth."
        )

    feature_columns = [c for c in frame.columns if c not in ("year", "target")]

    # Chronological split marker for later modeling; no random shuffle.
    split_index = int(len(frame) * 0.80)
    frame["dataset_partition"] = [
        "train" if i < split_index else "test"
        for i in range(len(frame))
    ]

    report = {
        "target_id": int(target_id),
        "target_name": target_meta["indicator_name"],
        "target_domain": target_meta["domain"],
        "predictor_ids": list(predictor_data.keys()),
        "predictor_names": [
            predictor_meta[i]["indicator_name"] for i in predictor_data
        ],
        "common_start_year": int(common_years[0]),
        "common_end_year": int(common_years[-1]),
        "common_year_count": len(common_years),
        "rows_before_lag_drop": original_rows,
        "rows_after_lag_drop": len(frame),
        "feature_count": len(feature_columns),
        "features": feature_columns,
        "train_rows": split_index,
        "test_rows": len(frame) - split_index,
        "leakage_policy": (
            "All predictors use information from t-1 or earlier. "
            "No random shuffling. No missing-value interpolation."
        ),
        "warning": (
            "This creates a supervised dataset; it does not prove predictors "
            "improve forecasts. Validate with rolling-origin backtesting."
        )
    }

    return frame, report


def main():
    parser = argparse.ArgumentParser(
        description="Create a leakage-aware EDIP supervised feature dataset."
    )
    parser.add_argument("--target-id", type=int, default=47)
    parser.add_argument(
        "--predictor-ids", type=int, nargs="*", default=[],
        help="Optional explicitly selected annual predictor indicator IDs."
    )
    parser.add_argument("--db", default=DEFAULT_DB_PATH)
    args = parser.parse_args()

    os.makedirs(OUTPUT_DIR, exist_ok=True)

    frame, report = build_features(
        args.target_id, args.predictor_ids, args.db
    )

    csv_path = os.path.join(
        OUTPUT_DIR, f"target_{args.target_id}_features.csv"
    )
    report_path = os.path.join(
        OUTPUT_DIR, f"target_{args.target_id}_feature_report.txt"
    )

    frame.to_csv(csv_path, index=False, encoding="utf-8-sig")
    with open(report_path, "w", encoding="utf-8") as f:
        for key, value in report.items():
            f.write(f"{key}: {value}\n")

    print("\n===== EDIP FEATURE ENGINEERING REPORT =====")
    for key, value in report.items():
        print(f"{key}: {value}")

    print("\nFiles created:")
    print(csv_path)
    print(report_path)
    print("\nNext: review feature quality, then evaluate predictors with")
    print("rolling-origin backtesting before training a final model.")


if __name__ == "__main__":
    main()
