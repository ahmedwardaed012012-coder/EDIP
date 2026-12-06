"""
EDIP Future Predictor - AI Insight Generator

Uses the existing Gemini configuration:
    GEMINI_API_KEY in EDIP/.env
    GEMINI_MODEL defaults to gemini-2.5-flash

The model receives only the generated EDIP forecast result and must not invent
external facts, causes, policy impacts, or unsupported numeric claims.
"""

import os
from pathlib import Path

try:
    from dotenv import load_dotenv
    load_dotenv(Path(__file__).resolve().parent / ".env")
except ImportError:
    pass

GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")


class InsightError(Exception):
    """Raised when AI forecast interpretation cannot be generated."""


def _compact_result(result):
    indicator = result.get("indicator") or {}
    scenarios = result.get("scenarios") or {}
    comparison = result.get("model_comparison") or {}
    selected_model = result.get("selected_model")

    selected_metrics = comparison.get(selected_model, {}) if isinstance(comparison, dict) else {}

    def rows(key):
        return [
            {"year": row.get("year"), "value": row.get("value")}
            for row in (scenarios.get(key) or {}).get("forecast", [])
        ]

    history = result.get("history") or []
    return {
        "indicator": indicator.get("name") or indicator.get("indicator_name") or "Unknown indicator",
        "domain": indicator.get("domain", "Unknown"),
        "unit": indicator.get("unit", "Not specified"),
        "last_observed_year": result.get("last_observed_year"),
        "history_start_year": history[0].get("year") if history else None,
        "history_end_value": history[-1].get("value") if history else None,
        "selected_model": selected_model,
        "selected_model_metrics": {
            key: selected_metrics.get(key)
            for key in ("mae", "rmse", "mape_pct", "backtest_points")
            if key in selected_metrics
        },
        "optimistic": rows("optimistic"),
        "baseline": rows("baseline"),
        "pessimistic": rows("pessimistic"),
        "assumptions": result.get("assumptions", {}),
        "warnings": result.get("warnings", []),
    }


def generate_forecast_insight(forecast_result, language="Arabic"):
    if not isinstance(forecast_result, dict):
        raise InsightError("A valid forecast result is required.")

    if not GEMINI_API_KEY:
        raise InsightError(
            "GEMINI_API_KEY is missing. Add it to EDIP/.env and restart Flask."
        )

    try:
        from google import genai
    except ImportError as exc:
        raise InsightError(
            "Gemini SDK is not installed. Install it with: pip install google-genai"
        ) from exc

    import json

    evidence = _compact_result(forecast_result)

    prompt = f"""
You are EDIP's development-indicators forecasting analyst.
Explain the supplied forecast to a non-specialist decision-maker.
Respond in {language}. Use clear, professional language and short sections.

STRICT EVIDENCE RULES:
- Use ONLY the evidence in the JSON below.
- Do not add outside facts about Egypt or the world.
- Do not invent numbers, events, causes, targets, or policy effects.
- Do not claim correlation or forecast implies causation.
- Explain that optimistic and pessimistic paths are illustrative sensitivity
  scenarios based on the supplied assumptions, not probabilities or policy impacts.
- Distinguish historical observations from future estimates.
- If the unit is missing or unclear, say so; do not guess it.
- Mention model backtest error as historical evaluation, not guaranteed future accuracy.
- If the data is insufficient to support a strong conclusion, say that plainly.

Write the answer with these headings:
1) What the indicator shows
2) What the forecast suggests
3) Scenario comparison
4) What decision-makers should watch
5) Important limitations

When useful, compare the first and last baseline forecast values and describe
the direction (rising, falling, or broadly stable). Only calculate a percentage
change if you can calculate it directly from supplied values. Do not overstate
small differences between scenarios.

EDIP FORECAST EVIDENCE:
{json.dumps(evidence, ensure_ascii=False, indent=2)}
"""

    try:
        client = genai.Client(api_key=GEMINI_API_KEY)
        response = client.models.generate_content(
            model=GEMINI_MODEL,
            contents=prompt
        )
        answer = getattr(response, "text", None)
        if not answer or not answer.strip():
            raise InsightError("Gemini returned an empty interpretation.")
        return answer.strip()
    except InsightError:
        raise
    except Exception as exc:
        raise InsightError(f"Gemini insight generation failed: {exc}") from exc
