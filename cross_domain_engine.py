"""
EDIP Cross-Domain Intelligence Engine
-------------------------------------
First safe implementation for statistical relationships between indicators
from different development domains. Reads from v_observations_unique and
does not modify the database.
"""

from __future__ import annotations

import os
import re
import sqlite3
from difflib import SequenceMatcher
from typing import Any

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(
    BASE_DIR, "database", "edip_unified_final_candidate.db"
)

try:
    from scipy.stats import pearsonr, spearmanr
    SCIPY_AVAILABLE = True
except Exception:
    pearsonr = spearmanr = None
    SCIPY_AVAILABLE = False


class CrossDomainError(Exception):
    """Raised when an indicator pair cannot be analyzed safely."""


ALLOWED_DOMAINS = {"Economy", "Environment", "Social"}
MIN_OVERLAP = 8


def _connect(db_path: str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    if not os.path.isfile(db_path):
        raise CrossDomainError(f"Database file not found: {db_path}")
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    return conn


def list_indicators(domain: str | None = None,
                    db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """Return indicators with available annual observations."""
    if domain and domain not in ALLOWED_DOMAINS:
        raise CrossDomainError("Invalid development domain.")

    conn = _connect(db_path)
    try:
        sql = """
            SELECT i.indicator_id, i.indicator_name, i.domain, i.unit,
                   i.frequency, COUNT(DISTINCT substr(o.observation_date,1,4))
                       AS observed_years,
                   MIN(substr(o.observation_date,1,4)) AS start_year,
                   MAX(substr(o.observation_date,1,4)) AS end_year
            FROM indicators i
            JOIN v_observations_unique o
              ON o.indicator_id = i.indicator_id
            WHERE o.value IS NOT NULL
              AND (o.dimensions_json IS NULL
                   OR TRIM(o.dimensions_json) IN ('', '{}'))
        """
        params: tuple = ()
        if domain:
            sql += " AND i.domain = ?"
            params = (domain,)
        sql += """
            GROUP BY i.indicator_id, i.indicator_name, i.domain,
                     i.unit, i.frequency
            ORDER BY i.domain, i.indicator_name
        """
        rows = conn.execute(sql, params).fetchall()
        return [dict(row) for row in rows]
    finally:
        conn.close()


def _load_annual_series(indicator_id: int,
                        db_path: str) -> tuple[dict[str, Any], dict[int, float]]:
    conn = _connect(db_path)
    try:
        meta = conn.execute(
            """SELECT indicator_id, indicator_name, domain, unit, frequency
               FROM indicators WHERE indicator_id = ?""",
            (int(indicator_id),)
        ).fetchone()
        if meta is None:
            raise CrossDomainError(f"Indicator ID {indicator_id} was not found.")

        rows = conn.execute(
            """SELECT observation_date, value, dimensions_json
               FROM v_observations_unique
               WHERE indicator_id = ?
               ORDER BY observation_date""",
            (int(indicator_id),)
        ).fetchall()
    finally:
        conn.close()

    series: dict[int, float] = {}
    for row in rows:
        dims = (row["dimensions_json"] or "{}").strip()
        if dims not in ("", "{}"):
            continue

        date_text = str(row["observation_date"] or "").strip()
        # This first version deliberately accepts year-level dates only.
        if not re.fullmatch(r"\d{4}", date_text):
            continue
        try:
            year = int(date_text)
            value = float(row["value"])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        if year in series:
            raise CrossDomainError(
                f"Indicator '{meta['indicator_name']}' has more than one "
                f"observation in {year}; resolve its frequency/dimensions first."
            )
        series[year] = value

    if len(series) < MIN_OVERLAP:
        raise CrossDomainError(
            f"Indicator '{meta['indicator_name']}' has only {len(series)} "
            f"usable annual observations; at least {MIN_OVERLAP} are required."
        )

    return dict(meta), series


def _correlation(x: np.ndarray, y: np.ndarray) -> dict[str, Any]:
    if len(x) < MIN_OVERLAP:
        raise CrossDomainError(
            f"At least {MIN_OVERLAP} overlapping years are required."
        )

    if np.std(x) == 0 or np.std(y) == 0:
        raise CrossDomainError("Correlation is undefined for a constant series.")

    pearson_value = float(np.corrcoef(x, y)[0, 1])
    spearman_value = None
    pearson_p = None
    spearman_p = None

    if SCIPY_AVAILABLE:
        p_result = pearsonr(x, y)
        s_result = spearmanr(x, y)
        pearson_value = float(p_result.statistic)
        pearson_p = float(p_result.pvalue)
        spearman_value = float(s_result.statistic)
        spearman_p = float(s_result.pvalue)
    else:
        # Rank correlation remains available without SciPy.
        rx = np.argsort(np.argsort(x)).astype(float)
        ry = np.argsort(np.argsort(y)).astype(float)
        spearman_value = float(np.corrcoef(rx, ry)[0, 1])

    return {
        "pearson_r": pearson_value,
        "pearson_p_value": pearson_p,
        "spearman_rho": spearman_value,
        "spearman_p_value": spearman_p,
        "statistical_test_available": SCIPY_AVAILABLE,
    }


def analyze_pair(indicator_x_id: int, indicator_y_id: int,
                 db_path: str = DEFAULT_DB_PATH,
                 max_lag: int = 3) -> dict[str, Any]:
    """
    Analyze two indicators from different domains using matching calendar years.
    Positive lag k means X in year t is compared with Y in year t+k.
    """
    if int(indicator_x_id) == int(indicator_y_id):
        raise CrossDomainError("Choose two different indicators.")

    meta_x, series_x = _load_annual_series(indicator_x_id, db_path)
    meta_y, series_y = _load_annual_series(indicator_y_id, db_path)

    if meta_x["domain"] == meta_y["domain"]:
        raise CrossDomainError(
            "Cross-Domain analysis requires indicators from two different domains."
        )

    if meta_x["domain"] not in ALLOWED_DOMAINS or meta_y["domain"] not in ALLOWED_DOMAINS:
        raise CrossDomainError("One of the indicators has an unsupported domain.")

    common_years = sorted(set(series_x).intersection(series_y))
    if len(common_years) < MIN_OVERLAP:
        raise CrossDomainError(
            f"Only {len(common_years)} overlapping years were found; "
            f"at least {MIN_OVERLAP} are required."
        )

    x = np.asarray([series_x[y] for y in common_years], dtype=float)
    y = np.asarray([series_y[y] for y in common_years], dtype=float)
    base_stats = _correlation(x, y)

    lag_results = []
    for lag in range(-abs(int(max_lag)), abs(int(max_lag)) + 1):
        paired = [
            (year, year + lag)
            for year in series_x
            if year + lag in series_y
        ]
        if len(paired) < MIN_OVERLAP:
            continue
        lag_x = np.asarray([series_x[a] for a, _ in paired], dtype=float)
        lag_y = np.asarray([series_y[b] for _, b in paired], dtype=float)
        if np.std(lag_x) == 0 or np.std(lag_y) == 0:
            continue
        lag_results.append({
            "lag_years": lag,
            "overlap": len(paired),
            "pearson_r": float(np.corrcoef(lag_x, lag_y)[0, 1]),
        })

    # Compare year-to-year changes to reduce the influence of shared long-run growth.
    consecutive_years = sorted(set(series_x).intersection(series_y))
    diff_pairs = [
        year for year in consecutive_years
        if year + 1 in series_x and year + 1 in series_y
    ]
    diff_stats = None
    if len(diff_pairs) >= MIN_OVERLAP:
        dx = np.asarray(
            [series_x[year + 1] - series_x[year] for year in diff_pairs],
            dtype=float
        )
        dy = np.asarray(
            [series_y[year + 1] - series_y[year] for year in diff_pairs],
            dtype=float
        )
        if np.std(dx) > 0 and np.std(dy) > 0:
            diff_stats = {
                **_correlation(dx, dy),
                "overlapping_changes": len(diff_pairs),
                "period": {
                    "start_year": diff_pairs[0] + 1,
                    "end_year": diff_pairs[-1] + 1,
                },
            }

    # Remove each series' linear time trend, then correlate the residuals.
    years_array = np.asarray(common_years, dtype=float)
    x_trend = np.polyval(np.polyfit(years_array, x, 1), years_array)
    y_trend = np.polyval(np.polyfit(years_array, y, 1), years_array)
    x_residuals = x - x_trend
    y_residuals = y - y_trend
    detrended_stats = None
    if np.std(x_residuals) > 0 and np.std(y_residuals) > 0:
        detrended_stats = _correlation(x_residuals, y_residuals)

    strength = abs(base_stats["pearson_r"])
    if strength >= 0.7:
        strength_label = "Strong"
    elif strength >= 0.4:
        strength_label = "Moderate"
    else:
        strength_label = "Weak"

    direction = "Positive" if base_stats["pearson_r"] > 0 else "Negative"

    return {
        "analysis": "cross_domain_correlation",
        "indicator_x": {
            "id": meta_x["indicator_id"],
            "name": meta_x["indicator_name"],
            "domain": meta_x["domain"],
            "unit": meta_x["unit"],
        },
        "indicator_y": {
            "id": meta_y["indicator_id"],
            "name": meta_y["indicator_name"],
            "domain": meta_y["domain"],
            "unit": meta_y["unit"],
        },
        "period": {
            "start_year": common_years[0],
            "end_year": common_years[-1],
            "overlapping_years": len(common_years),
            "years": common_years,
        },
        "statistics": {
            **base_stats,
            "strength": strength_label,
            "direction": direction,
        },
        "robustness_checks": {
            "first_difference_correlation": diff_stats,
            "detrended_correlation": detrended_stats,
            "note": (
                "These checks help assess whether the level correlation is "
                "driven by shared time trends. They do not establish causality."
            ),
        },
        "lag_analysis": lag_results,
        "chart": {
            "labels": common_years,
            "series_x": [float(v) for v in x],
            "series_y": [float(v) for v in y],
        },
        "limitations": [
            "Correlation describes association, not causation.",
            "The analysis uses matching year-level observations only.",
            "Indicators with dimensions/sub-series are excluded in this first version.",
            "Different units are allowed for correlation, but their definitions "
            "and source metadata should be reviewed before interpretation.",
            "Lagged correlations are exploratory and do not establish causality.",
            "First-difference and detrended correlations are robustness checks; "
            "their p-values do not account for all time-series dependence.",
        ],
    }


def _normalize_label(value: Any) -> str:
    text = str(value or "").lower()
    text = re.sub(r"\([^)]*\)", " ", text)
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return " ".join(text.split())


def _semantic_similarity(name_a: str, name_b: str) -> float:
    """Conservative name similarity heuristic; not an ontology."""
    a = _normalize_label(name_a)
    b = _normalize_label(name_b)
    if not a or not b:
        return 0.0
    seq = SequenceMatcher(None, a, b).ratio()
    ta, tb = set(a.split()), set(b.split())
    jaccard = len(ta & tb) / max(1, len(ta | tb))
    return max(seq, jaccard)


def _metadata_quality_flags(meta: dict[str, Any]) -> list[str]:
    flags = []
    unit = str(meta.get("unit") or "").strip().lower()
    if not unit or any(marker in unit for marker in (
        "check", "specified in", "use source", "metadata", "unknown", "n/a"
    )):
        flags.append("unit_metadata_needs_review")

    frequency = str(meta.get("frequency") or "").strip().lower()
    if frequency and not any(token in frequency for token in (
        "annual", "year", "yearly", "annually"
    )):
        flags.append("frequency_metadata_needs_review")
    elif not frequency:
        flags.append("frequency_metadata_missing")
    return flags


def _relationship_quality(
    meta_x: dict[str, Any],
    meta_y: dict[str, Any],
    metrics: dict[str, Any],
    series_x: dict[int, float],
    series_y: dict[int, float],
) -> dict[str, Any]:
    """
    Heuristic data/metadata quality indicator (0-100), not a probability
    and not a measure of causal validity.
    """
    flags = []
    score = 0

    overlap = metrics["overlap"]
    if overlap >= 20:
        score += 25
    elif overlap >= 12:
        score += 18
    else:
        score += 10

    coverage = overlap / max(1, min(len(series_x), len(series_y)))
    if coverage >= 0.9:
        score += 20
    elif coverage >= 0.7:
        score += 14
    else:
        score += 7
        flags.append("limited_overlap_coverage")

    for meta in (meta_x, meta_y):
        flags.extend(_metadata_quality_flags(meta))
    if not any(flag == "unit_metadata_needs_review" for flag in flags):
        score += 15
    if not any(flag in ("frequency_metadata_needs_review",
                        "frequency_metadata_missing") for flag in flags):
        score += 10

    name_similarity = _semantic_similarity(
        meta_x.get("indicator_name"), meta_y.get("indicator_name")
    )
    possible_duplicate = name_similarity >= 0.78
    if possible_duplicate:
        flags.append("possible_same_concept_or_duplicate_indicator")
        score -= 25
    else:
        score += 10

    raw_r = metrics["raw"]["pearson_r"]
    diff = metrics["first_difference"]
    detrended = metrics["detrended"]
    if diff is not None and detrended is not None:
        signs = [np.sign(raw_r), np.sign(diff["pearson_r"]),
                 np.sign(detrended["pearson_r"])]
        if len(set(signs)) == 1:
            score += 20
        else:
            flags.append("relationship_changes_across_robustness_metrics")
            score += 5
    elif detrended is not None:
        score += 10
        flags.append("first_difference_check_unavailable")
    else:
        flags.append("robustness_checks_incomplete")

    score = max(0, min(100, int(round(score))))
    if score >= 75:
        label = "Higher data/metadata quality"
    elif score >= 50:
        label = "Moderate data/metadata quality"
    else:
        label = "Needs review"

    return {
        "score": score,
        "label": label,
        "possible_duplicate_or_same_concept": possible_duplicate,
        "name_similarity": round(name_similarity, 3),
        "flags": sorted(set(flags)),
        "method_note": (
            "Heuristic screening score based on overlap, metadata completeness, "
            "name similarity and consistency across correlation checks. "
            "It is not a probability, significance test, or causal-validity score."
        ),
    }



def _benjamini_hochberg(p_values: list[float | None]) -> list[float | None]:
    """Benjamini-Hochberg FDR q-values, preserving None entries."""
    valid = [(idx, float(p)) for idx, p in enumerate(p_values)
             if p is not None and np.isfinite(p) and 0 <= float(p) <= 1]
    adjusted: list[float | None] = [None] * len(p_values)
    if not valid:
        return adjusted

    valid.sort(key=lambda item: item[1])
    m = len(valid)
    running_min = 1.0
    for rank_index in range(m - 1, -1, -1):
        original_index, p_value = valid[rank_index]
        rank = rank_index + 1
        q_value = min(1.0, p_value * m / rank)
        running_min = min(running_min, q_value)
        adjusted[original_index] = float(running_min)
    return adjusted


def _load_all_annual_series(db_path: str):
    """Load eligible annual series in two database reads."""
    conn = _connect(db_path)
    try:
        metadata_rows = conn.execute("""
            SELECT indicator_id, indicator_name, domain, unit, frequency
            FROM indicators
            WHERE domain IN ('Economy', 'Environment', 'Social')
            ORDER BY domain, indicator_name
        """).fetchall()

        observation_rows = conn.execute("""
            SELECT indicator_id, observation_date, value, dimensions_json
            FROM v_observations_unique
            WHERE value IS NOT NULL
            ORDER BY indicator_id, observation_date
        """).fetchall()
    finally:
        conn.close()

    metadata = {int(row["indicator_id"]): dict(row) for row in metadata_rows}
    series_map: dict[int, dict[int, float]] = {
        indicator_id: {} for indicator_id in metadata
    }
    duplicate_ids: set[int] = set()

    for row in observation_rows:
        indicator_id = int(row["indicator_id"])
        if indicator_id not in metadata or indicator_id in duplicate_ids:
            continue
        dims = (row["dimensions_json"] or "{}").strip()
        if dims not in ("", "{}"):
            continue
        date_text = str(row["observation_date"] or "").strip()
        if not re.fullmatch(r"\d{4}", date_text):
            continue
        try:
            year = int(date_text)
            value = float(row["value"])
        except (TypeError, ValueError):
            continue
        if not np.isfinite(value):
            continue
        if year in series_map[indicator_id]:
            # Do not silently select one of multiple annual values.
            duplicate_ids.add(indicator_id)
            series_map[indicator_id].clear()
            continue
        series_map[indicator_id][year] = value

    eligible = {}
    skipped = {"insufficient_annual_data": 0, "duplicate_year_values": 0}
    for indicator_id, values in series_map.items():
        if indicator_id in duplicate_ids:
            skipped["duplicate_year_values"] += 1
        elif len(values) < MIN_OVERLAP:
            skipped["insufficient_annual_data"] += 1
        else:
            eligible[indicator_id] = (metadata[indicator_id], values)
    return eligible, skipped


def _pair_discovery_metrics(series_x: dict[int, float],
                            series_y: dict[int, float],
                            min_overlap: int) -> dict[str, Any] | None:
    common = sorted(set(series_x).intersection(series_y))
    if len(common) < min_overlap:
        return None

    x = np.asarray([series_x[year] for year in common], dtype=float)
    y = np.asarray([series_y[year] for year in common], dtype=float)
    if np.std(x) == 0 or np.std(y) == 0:
        return None

    raw = _correlation(x, y)

    # Consecutive year-to-year changes, only where both series have t and t+1.
    change_years = [
        year for year in common
        if year + 1 in series_x and year + 1 in series_y
    ]
    first_difference = None
    if len(change_years) >= min_overlap:
        dx = np.asarray([series_x[y0 + 1] - series_x[y0]
                         for y0 in change_years], dtype=float)
        dy = np.asarray([series_y[y0 + 1] - series_y[y0]
                         for y0 in change_years], dtype=float)
        if np.std(dx) > 0 and np.std(dy) > 0:
            first_difference = _correlation(dx, dy)

    years_array = np.asarray(common, dtype=float)
    rx = x - np.polyval(np.polyfit(years_array, x, 1), years_array)
    ry = y - np.polyval(np.polyfit(years_array, y, 1), years_array)
    detrended = None
    if np.std(rx) > 0 and np.std(ry) > 0:
        detrended = _correlation(rx, ry)

    return {
        "overlap": len(common),
        "start_year": common[0],
        "end_year": common[-1],
        "raw": raw,
        "first_difference": first_difference,
        "detrended": detrended,
    }


def discover_relationships(db_path: str = DEFAULT_DB_PATH,
                            domains: list[str] | None = None,
                            min_overlap: int = MIN_OVERLAP,
                            metric: str = "detrended",
                            top: int = 50) -> dict[str, Any]:
    """
    Rank cross-domain indicator pairs. FDR correction is applied to the
    selected metric's Pearson p-values after all eligible pairs are tested.
    """
    if metric not in {"raw", "first_difference", "detrended"}:
        raise CrossDomainError(
            "metric must be raw, first_difference, or detrended."
        )
    if min_overlap < MIN_OVERLAP:
        raise CrossDomainError(
            f"min_overlap cannot be lower than {MIN_OVERLAP}."
        )
    if domains:
        invalid = set(domains) - ALLOWED_DOMAINS
        if invalid or len(set(domains)) < 2:
            raise CrossDomainError(
                "Choose at least two valid domains: Economy, Environment, Social."
            )
        domains = list(dict.fromkeys(domains))

    eligible, skipped_indicators = _load_all_annual_series(db_path)
    selected = {
        indicator_id: item for indicator_id, item in eligible.items()
        if domains is None or item[0]["domain"] in domains
    }

    ids = list(selected)
    results = []
    pairs_tested = 0
    pairs_skipped_overlap_or_variance = 0

    for i, id_x in enumerate(ids):
        meta_x, series_x = selected[id_x]
        for id_y in ids[i + 1:]:
            meta_y, series_y = selected[id_y]
            if meta_x["domain"] == meta_y["domain"]:
                continue
            pairs_tested += 1
            metrics = _pair_discovery_metrics(series_x, series_y, min_overlap)
            if metrics is None:
                pairs_skipped_overlap_or_variance += 1
                continue
            chosen = metrics[metric]
            if chosen is None:
                pairs_skipped_overlap_or_variance += 1
                continue

            results.append({
                "indicator_x": {
                    "id": int(meta_x["indicator_id"]),
                    "name": meta_x["indicator_name"],
                    "domain": meta_x["domain"],
                    "unit": meta_x["unit"],
                },
                "indicator_y": {
                    "id": int(meta_y["indicator_id"]),
                    "name": meta_y["indicator_name"],
                    "domain": meta_y["domain"],
                    "unit": meta_y["unit"],
                },
                "overlap": metrics["overlap"],
                "period": {
                    "start_year": metrics["start_year"],
                    "end_year": metrics["end_year"],
                },
                "raw": metrics["raw"],
                "first_difference": metrics["first_difference"],
                "detrended": metrics["detrended"],
                "ranking_metric": metric,
                "ranking_r": chosen["pearson_r"],
                "ranking_p_value": chosen["pearson_p_value"],
                "series_lengths": {
                    "x": len(series_x),
                    "y": len(series_y),
                },
            })
            results[-1]["quality_control"] = _relationship_quality(
                meta_x, meta_y, metrics, series_x, series_y
            )

    q_values = _benjamini_hochberg(
        [row["ranking_p_value"] for row in results]
    )
    for row, q_value in zip(results, q_values):
        row["ranking_q_value_bh"] = q_value
        row["fdr_significant_05"] = (
            q_value is not None and q_value < 0.05
        )

    # Rank by QC score first, then FDR-adjusted significance and |r|.
    # This is a review queue, not a claim that high-score pairs are causal.
    results.sort(key=lambda row: (
        -row["quality_control"]["score"],
        row["ranking_q_value_bh"] is None,
        row["ranking_q_value_bh"] if row["ranking_q_value_bh"] is not None else 1,
        -abs(row["ranking_r"]),
    ))

    safe_top = max(1, min(int(top), 500))
    return {
        "analysis": "cross_domain_relationship_discovery",
        "database": os.path.basename(db_path),
        "domains": domains or sorted(ALLOWED_DOMAINS),
        "settings": {
            "minimum_overlap_years": min_overlap,
            "ranking_metric": metric,
            "top_results_requested": safe_top,
            "fdr_method": "Benjamini-Hochberg",
            "fdr_threshold": 0.05,
        },
        "summary": {
            "eligible_indicators": len(selected),
            "cross_domain_pairs_tested": pairs_tested,
            "pairs_skipped_overlap_or_variance": pairs_skipped_overlap_or_variance,
            "valid_pairs_ranked": len(results),
            "fdr_significant_pairs": sum(
                1 for row in results if row["fdr_significant_05"]
            ),
            "possible_duplicate_or_same_concept_pairs": sum(
                1 for row in results
                if row["quality_control"]["possible_duplicate_or_same_concept"]
            ),
            "pairs_needing_metadata_review": sum(
                1 for row in results
                if row["quality_control"]["flags"]
            ),
            "skipped_indicators": skipped_indicators,
        },
        "results": results[:safe_top],
        "interpretation_warning": [
            "These are exploratory associations, not causal effects.",
            "BH-FDR reduces false discoveries from testing many pairs, "
            "but does not correct time-series autocorrelation.",
            "Conventional correlation p-values may be optimistic when annual "
            "observations are serially dependent.",
            "Review indicator definitions, units, source quality and coverage "
            "before interpreting a relationship.",
            "First-difference and detrended results can differ substantially "
            "from raw-level correlations; compare all three metrics.",
            "Quality scores are heuristic data/metadata screening aids, not "
            "probabilities, causal-validity scores, or replacements for expert review.",
            "Possible duplicate/same-concept flags are name-based heuristics and "
            "must be checked against indicator definitions and source metadata.",
        ],
    }


def list_selectable_indicators(domain: str | None = None,
                               db_path: str = DEFAULT_DB_PATH) -> list[dict[str, Any]]:
    """
    Return only indicators that pass the engine's annual-series eligibility
    checks. These are the options shown in the manual-analysis selectors.
    """
    if domain and domain not in ALLOWED_DOMAINS:
        raise CrossDomainError("Invalid development domain.")

    eligible, _skipped = _load_all_annual_series(db_path)
    output = []
    for indicator_id, (meta, series) in eligible.items():
        if domain and meta["domain"] != domain:
            continue
        years = sorted(series)
        output.append({
            "indicator_id": int(indicator_id),
            "indicator_name": meta["indicator_name"],
            "domain": meta["domain"],
            "unit": meta.get("unit"),
            "frequency": meta.get("frequency"),
            "observed_years": len(series),
            "start_year": years[0],
            "end_year": years[-1],
        })
    return sorted(output, key=lambda row: (row["domain"], row["indicator_name"].lower()))


def analyze_selected_indicators(indicator_ids: list[int],
                                db_path: str = DEFAULT_DB_PATH) -> dict[str, Any]:
    """
    Analyze two or three selected indicators by computing every cross-domain
    pair. With three indicators this returns the three pairwise comparisons;
    it does not claim a multivariate or causal effect.
    """
    if not isinstance(indicator_ids, list) or len(indicator_ids) not in (2, 3):
        raise CrossDomainError("Select exactly two or three indicators.")

    try:
        ids = [int(value) for value in indicator_ids]
    except (TypeError, ValueError):
        raise CrossDomainError("Indicator selections must be valid IDs.")

    if len(set(ids)) != len(ids):
        raise CrossDomainError("Please select different indicators.")

    metadata = []
    for indicator_id in ids:
        meta, _series = _load_annual_series(indicator_id, db_path)
        if meta["domain"] not in ALLOWED_DOMAINS:
            raise CrossDomainError("An indicator belongs to an unsupported domain.")
        metadata.append(meta)

    domains = [meta["domain"] for meta in metadata]
    if len(set(domains)) != len(domains):
        raise CrossDomainError(
            "Manual Cross-Domain analysis requires each selected indicator "
            "to come from a different domain."
        )

    comparisons = []
    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            comparisons.append(analyze_pair(ids[i], ids[j], db_path=db_path))

    common_years = None
    series_by_id = {}
    for indicator_id in ids:
        _meta, series = _load_annual_series(indicator_id, db_path)
        series_by_id[indicator_id] = series
    common_years = sorted(set.intersection(
        *(set(series_by_id[indicator_id]) for indicator_id in ids)
    ))

    return {
        "analysis": "selected_cross_domain_indicators",
        "selected_indicators": [
            {
                "id": int(meta["indicator_id"]),
                "name": meta["indicator_name"],
                "domain": meta["domain"],
                "unit": meta.get("unit"),
                "frequency": meta.get("frequency"),
            }
            for meta in metadata
        ],
        "selected_indicator_count": len(ids),
        "pairwise_comparison_count": len(comparisons),
        "pairwise_comparisons": comparisons,
        "all_indicators_common_period": {
            "start_year": common_years[0] if common_years else None,
            "end_year": common_years[-1] if common_years else None,
            "overlapping_years": len(common_years),
            "years": common_years,
        },
        "interpretation_note": (
            "For three selected indicators, the engine reports all three "
            "pairwise relationships. Pairwise correlation does not measure "
            "a joint multivariate effect and does not establish causation."
        ),
    }



if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description="EDIP Cross-Domain Engine")
    parser.add_argument("--db", default=DEFAULT_DB_PATH)
    parser.add_argument("--list-domain", choices=sorted(ALLOWED_DOMAINS))
    parser.add_argument("--x", type=int, help="First indicator ID")
    parser.add_argument("--y", type=int, help="Second indicator ID")
    parser.add_argument("--discover", action="store_true",
                        help="Discover relationships across different domains")
    parser.add_argument("--domains", type=str,
                        help="Comma-separated domains, e.g. Economy,Environment")
    parser.add_argument("--min-overlap", type=int, default=MIN_OVERLAP)
    parser.add_argument("--metric", choices=["raw", "first_difference", "detrended"],
                        default="detrended")
    parser.add_argument("--top", type=int, default=50)
    args = parser.parse_args()

    if args.discover:
        chosen_domains = (
            [part.strip() for part in args.domains.split(",") if part.strip()]
            if args.domains else None
        )
        output = discover_relationships(
            args.db, chosen_domains, args.min_overlap, args.metric, args.top
        )
        print(json.dumps(output, ensure_ascii=False, indent=2))
    elif args.list_domain:
        print(json.dumps(list_indicators(args.list_domain, args.db),
                         ensure_ascii=False, indent=2))
    elif args.x is not None and args.y is not None:
        print(json.dumps(analyze_pair(args.x, args.y, args.db),
                         ensure_ascii=False, indent=2))
    else:
        parser.error(
            "Use --discover, --list-domain DOMAIN, or provide both --x and --y."
        )
