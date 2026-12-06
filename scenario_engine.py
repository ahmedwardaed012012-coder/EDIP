"""
EDIP Scenario Engine
====================
Creates transparent illustrative scenarios around the baseline forecast.

IMPORTANT:
- Baseline comes directly from prediction_engine.predict_indicator().
- Optimistic/Pessimistic are assumption-based paths, NOT causal policy forecasts.
- Default assumption: each scenario moves by +/- 1% of the last observed value
  for every forecast year, relative to the baseline.
- Change the adjustment percentage when calling generate_scenarios().

Example:
    from scenario_engine import generate_scenarios
    result = generate_scenarios(47, 2030)
    print(result["scenarios"]["optimistic"]["forecast"])

CLI:
    python scenario_engine.py --indicator-id 47 --target-year 2030
"""

import argparse
import json
import os

from prediction_engine import predict_indicator, PredictionError


def generate_scenarios(
    indicator_id,
    target_year,
    db_path=None,
    adjustment_pct=1.0
):
    """
    adjustment_pct is a percentage of the last observed level per year.
    Example: 1.0 means +/- 1% of the last observed value for each forecast year.
    """
    try:
        adjustment_pct = float(adjustment_pct)
    except (TypeError, ValueError):
        raise ValueError("adjustment_pct must be a number.")

    if adjustment_pct < 0 or adjustment_pct > 25:
        raise ValueError("adjustment_pct must be between 0 and 25 percent.")

    if db_path:
        baseline = predict_indicator(indicator_id, target_year, db_path=db_path)
    else:
        baseline = predict_indicator(indicator_id, target_year)

    forecast_rows = baseline["forecast"]
    last_value = float(baseline["history"][-1]["value"])
    annual_step = abs(last_value) * (adjustment_pct / 100.0)

    optimistic = []
    baseline_rows = []
    pessimistic = []

    for step, row in enumerate(forecast_rows, start=1):
        base_value = float(row["predicted"])
        shift = annual_step * step

        baseline_rows.append({
            "year": int(row["year"]),
            "value": base_value
        })
        optimistic.append({
            "year": int(row["year"]),
            "value": base_value + shift
        })
        pessimistic.append({
            "year": int(row["year"]),
            "value": base_value - shift
        })

    result = {
        "indicator": baseline["indicator"],
        "last_observed_year": baseline["last_observed_year"],
        "target_year": int(target_year),
        "selected_model": baseline["selected_model"],
        "model_comparison": baseline["model_comparison"],
        "history": baseline["history"],
        "scenarios": {
            "optimistic": {"label": "Optimistic", "forecast": optimistic},
            "baseline": {"label": "Baseline", "forecast": baseline_rows},
            "pessimistic": {"label": "Pessimistic", "forecast": pessimistic}
        },
        "assumptions": {
            "method": "Illustrative additive level adjustment",
            "adjustment_pct_of_last_observed_value_per_year": adjustment_pct,
            "description": (
                "Optimistic and pessimistic paths are created by adding or "
                "subtracting a fixed annual amount equal to the selected "
                "percentage of the last observed value. The adjustment grows "
                "linearly with the forecast horizon."
            ),
            "interpretation": (
                "These are illustrative sensitivity scenarios, not causal "
                "policy impacts or probabilities. The adjustment is a user-"
                "controlled assumption and should be justified for each indicator."
            )
        },
        "chart": {
            "historical_labels": [x["year"] for x in baseline["history"]],
            "historical_values": [x["value"] for x in baseline["history"]],
            "forecast_labels": [x["year"] for x in baseline_rows],
            "optimistic_values": [x["value"] for x in optimistic],
            "baseline_values": [x["value"] for x in baseline_rows],
            "pessimistic_values": [x["value"] for x in pessimistic],
            "baseline_lower_bound": [
                x["lower_90_approx"] for x in forecast_rows
            ],
            "baseline_upper_bound": [
                x["upper_90_approx"] for x in forecast_rows
            ]
        },
        "warnings": baseline["warnings"] + [
            "Optimistic and pessimistic paths are illustrative assumptions, not model-generated probabilities.",
            "The same adjustment percentage is not necessarily suitable for every indicator."
        ]
    }
    return result


def main():
    parser = argparse.ArgumentParser(
        description="Generate EDIP optimistic, baseline, and pessimistic scenarios."
    )
    parser.add_argument("--indicator-id", type=int, default=47)
    parser.add_argument("--target-year", type=int, default=2030)
    parser.add_argument("--adjustment-pct", type=float, default=1.0)
    parser.add_argument("--db", default=None)
    parser.add_argument("--output", default=None)
    args = parser.parse_args()

    result = generate_scenarios(
        indicator_id=args.indicator_id,
        target_year=args.target_year,
        db_path=args.db,
        adjustment_pct=args.adjustment_pct
    )

    print("\n===== EDIP SCENARIO ENGINE =====")
    print("Indicator:", result["indicator"]["name"])
    print("Selected model:", result["selected_model"])
    print("Adjustment:", args.adjustment_pct, "% of last observed value per year")
    print("\nSCENARIOS")
    for key in ("optimistic", "baseline", "pessimistic"):
        print("\n" + result["scenarios"][key]["label"])
        for row in result["scenarios"][key]["forecast"]:
            print(row)

    if args.output:
        output_path = os.path.abspath(args.output)
        os.makedirs(os.path.dirname(output_path), exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print("\nSaved JSON:", output_path)

    print("\nScenario data generated successfully.")
    print("Note: scenarios are illustrative, not causal predictions.")


if __name__ == "__main__":
    main()
