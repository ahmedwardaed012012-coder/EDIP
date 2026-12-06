"""
EDIP Indicator Relationship Analyzer
------------------------------------
Discovers statistically associated annual indicators in the EDIP SQLite database.

Outputs:
- indicator_relationships.xlsx (if pandas + openpyxl are installed)
- indicator_relationships_correlations.csv
- indicator_relationships_lags.csv
- indicator_relationships_data_quality.csv

Important:
Correlation and lagged correlation are exploratory associations, NOT proof
of causation and NOT sufficient alone for selecting forecasting predictors.
The script excludes dimensioned and duplicate-year series instead of silently
combining different sub-series.
"""

import os
import json
import sqlite3
import argparse
import itertools
import math
from collections import defaultdict

import numpy as np

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_DB_PATH = os.path.join(
    BASE_DIR, "database", "edip_unified_final_candidate.db"
)
MIN_OVERLAP = 12
MAX_LAG = 3


def safe_float(value):
    try:
        x = float(value)
        return x if math.isfinite(x) else None
    except (TypeError, ValueError):
        return None


def is_empty_dimensions(raw):
    if raw is None or str(raw).strip() in ("", "{}"):
        return True
    try:
        parsed = json.loads(raw)
        return parsed in ({}, None, [])
    except Exception:
        return False


def pearson_corr(x, y):
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(x) < 2 or np.std(x) < 1e-12 or np.std(y) < 1e-12:
        return None
    return float(np.corrcoef(x, y)[0, 1])


def spearman_corr(x, y):
    # Rank-based correlation without requiring scipy.
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)

    def ranks(a):
        order = np.argsort(a, kind="mergesort")
        r = np.empty(len(a), dtype=float)
        sorted_a = a[order]
        i = 0
        while i < len(a):
            j = i + 1
            while j < len(a) and sorted_a[j] == sorted_a[i]:
                j += 1
            avg_rank = (i + 1 + j) / 2.0
            r[order[i:j]] = avg_rank
            i = j
        return r

    return pearson_corr(ranks(x), ranks(y))


def load_annual_series(db_path):
    if not os.path.exists(db_path):
        raise FileNotFoundError(
            f"Database not found: {db_path}\n"
            "Check DEFAULT_DB_PATH at the top of this script."
        )

    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        indicators = conn.execute(
            """SELECT indicator_id, indicator_name, domain, unit, frequency
               FROM indicators ORDER BY domain, indicator_name"""
        ).fetchall()

        rows = conn.execute(
            """SELECT indicator_id, observation_date, value, dimensions_json
               FROM observations ORDER BY indicator_id, observation_date"""
        ).fetchall()
    finally:
        conn.close()

    by_indicator = defaultdict(list)
    for row in rows:
        by_indicator[row["indicator_id"]].append(row)

    series = {}
    quality = []

    for ind in indicators:
        iid = ind["indicator_id"]
        freq = (ind["frequency"] or "").strip().lower()
        reason = ""
        data = defaultdict(list)

        if freq not in ("annual", "yearly", "unknown", ""):
            quality.append({
                "indicator_id": iid,
                "indicator_name": ind["indicator_name"],
                "domain": ind["domain"],
                "frequency": ind["frequency"],
                "valid_years": 0,
                "status": "EXCLUDED",
                "reason": "Non-annual frequency"
            })
            continue

        dimensioned = False
        invalid_dates = 0

        for row in by_indicator.get(iid, []):
            if not is_empty_dimensions(row["dimensions_json"]):
                dimensioned = True
                continue

            date_text = str(row["observation_date"] or "").strip()
            try:
                year = int(date_text[:4])
                if year < 1800 or year > 2200:
                    raise ValueError
            except Exception:
                invalid_dates += 1
                continue

            value = safe_float(row["value"])
            if value is not None:
                data[year].append(value)

        if dimensioned:
            reason = "Contains dimensional sub-series; must be separated before analysis"
        elif not data:
            reason = "No valid annual observations"
        else:
            duplicate_years = [y for y, vals in data.items() if len(vals) > 1]
            if duplicate_years:
                reason = "Duplicate observations in year(s): " + ", ".join(
                    map(str, duplicate_years[:8])
                )

        if reason:
            quality.append({
                "indicator_id": iid,
                "indicator_name": ind["indicator_name"],
                "domain": ind["domain"],
                "frequency": ind["frequency"],
                "valid_years": len(data),
                "status": "EXCLUDED",
                "reason": reason
            })
            continue

        clean = {year: vals[0] for year, vals in data.items()}
        if len(clean) < MIN_OVERLAP:
            quality.append({
                "indicator_id": iid,
                "indicator_name": ind["indicator_name"],
                "domain": ind["domain"],
                "frequency": ind["frequency"],
                "valid_years": len(clean),
                "status": "EXCLUDED",
                "reason": f"Fewer than {MIN_OVERLAP} annual observations"
            })
            continue

        series[iid] = {
            "metadata": dict(ind),
            "values": clean
        }
        quality.append({
            "indicator_id": iid,
            "indicator_name": ind["indicator_name"],
            "domain": ind["domain"],
            "frequency": ind["frequency"],
            "valid_years": len(clean),
            "status": "INCLUDED",
            "reason": f"Eligible for pair analysis; invalid dates skipped: {invalid_dates}"
        })

    return series, quality


def align_pair(a, b):
    common_years = sorted(set(a["values"]) & set(b["values"]))
    if len(common_years) < MIN_OVERLAP:
        return None
    x = [a["values"][year] for year in common_years]
    y = [b["values"][year] for year in common_years]
    return common_years, np.asarray(x, dtype=float), np.asarray(y, dtype=float)


def analyze_relationships(series):
    correlations = []
    lag_results = []
    ids = list(series.keys())

    for id_a, id_b in itertools.combinations(ids, 2):
        a, b = series[id_a], series[id_b]
        aligned = align_pair(a, b)
        if aligned is None:
            continue

        years, x, y = aligned
        r = pearson_corr(x, y)
        rho = spearman_corr(x, y)
        if r is None or rho is None:
            continue

        domain_a = a["metadata"]["domain"] or "Unknown"
        domain_b = b["metadata"]["domain"] or "Unknown"

        correlations.append({
            "indicator_a_id": id_a,
            "indicator_a": a["metadata"]["indicator_name"],
            "domain_a": domain_a,
            "unit_a": a["metadata"]["unit"],
            "indicator_b_id": id_b,
            "indicator_b": b["metadata"]["indicator_name"],
            "domain_b": domain_b,
            "unit_b": b["metadata"]["unit"],
            "overlap_years": len(years),
            "start_year": years[0],
            "end_year": years[-1],
            "pearson_r": r,
            "spearman_rho": rho,
            "relationship_strength": (
                "Strong" if abs(r) >= 0.70 else
                "Moderate" if abs(r) >= 0.40 else "Weak"
            ),
            "domain_relationship": (
                "Cross-domain" if domain_a != domain_b else "Within-domain"
            ),
            "interpretation": "Positive association" if r > 0 else "Negative association"
        })

        # Lag convention: positive lag k compares A(t-k) with B(t).
        # This is exploratory temporal association, not causal evidence.
        for lag in range(-MAX_LAG, MAX_LAG + 1):
            if lag > 0:
                xa, yb = x[:-lag], y[lag:]
                lag_years = years[lag:]
            elif lag < 0:
                xa, yb = x[-lag:], y[:lag]
                lag_years = years[:lag]
            else:
                xa, yb = x, y
                lag_years = years

            if len(xa) < MIN_OVERLAP:
                continue
            lag_r = pearson_corr(xa, yb)
            if lag_r is None:
                continue

            lag_results.append({
                "indicator_a_id": id_a,
                "indicator_a": a["metadata"]["indicator_name"],
                "domain_a": domain_a,
                "indicator_b_id": id_b,
                "indicator_b": b["metadata"]["indicator_name"],
                "domain_b": domain_b,
                "lag_years": lag,
                "overlap_years": len(xa),
                "start_year": lag_years[0],
                "end_year": lag_years[-1],
                "pearson_r": lag_r,
                "absolute_correlation": abs(lag_r),
                "note": (
                    "A leads B" if lag > 0 else
                    "B leads A" if lag < 0 else
                    "Same-year association"
                )
            })

    correlations.sort(
        key=lambda row: (row["overlap_years"], abs(row["pearson_r"])),
        reverse=True
    )
    lag_results.sort(
        key=lambda row: (row["overlap_years"], row["absolute_correlation"]),
        reverse=True
    )
    return correlations, lag_results


def save_reports(correlations, lags, quality, output_dir):
    os.makedirs(output_dir, exist_ok=True)

    corr_path = os.path.join(output_dir, "indicator_relationships_correlations.csv")
    lag_path = os.path.join(output_dir, "indicator_relationships_lags.csv")
    quality_path = os.path.join(output_dir, "indicator_relationships_data_quality.csv")

    def write_csv(path, rows):
        if not rows:
            with open(path, "w", encoding="utf-8-sig") as f:
                f.write("No records found\n")
            return
        import csv
        with open(path, "w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    write_csv(corr_path, correlations)
    write_csv(lag_path, lags)
    write_csv(quality_path, quality)

    xlsx_path = os.path.join(output_dir, "indicator_relationships.xlsx")
    try:
        from openpyxl import Workbook
        wb = Workbook(write_only=True)
        for sheet_name, rows in [
            ("Correlations", correlations),
            ("Lag Analysis", lags),
            ("Data Quality", quality),
        ]:
            ws = wb.create_sheet(title=sheet_name)
            if rows:
                headers = list(rows[0].keys())
                ws.append(headers)
                for row in rows:
                    ws.append([row.get(header) for header in headers])
            else:
                ws.append(["No records found"])
        wb.save(xlsx_path)
        return [xlsx_path, corr_path, lag_path, quality_path]
    except Exception as exc:
        print(f"Excel export unavailable ({exc}); CSV reports were created.")
        return [corr_path, lag_path, quality_path]


def main():
    parser = argparse.ArgumentParser(
        description="Analyze annual indicator relationships in EDIP."
    )
    parser.add_argument("--db", default=DEFAULT_DB_PATH, help="SQLite database path")
    parser.add_argument("--output", default=BASE_DIR, help="Output directory")
    args = parser.parse_args()

    print("EDIP INDICATOR RELATIONSHIP ANALYZER")
    print("Database:", args.db)

    series, quality = load_annual_series(args.db)
    print("Eligible clean annual indicators:", len(series))

    correlations, lags = analyze_relationships(series)
    print("Comparable indicator pairs:", len(correlations))
    print("Lagged comparisons:", len(lags))

    files = save_reports(correlations, lags, quality, args.output)
    print("\nReports created:")
    for file_path in files:
        print("-", file_path)

    print("\nTop 15 exploratory associations:")
    for row in correlations[:15]:
        print(
            f'{row["indicator_a"]} <-> {row["indicator_b"]} | '
            f'r={row["pearson_r"]:.3f} | '
            f'years={row["overlap_years"]} | '
            f'{row["domain_relationship"]}'
        )

    print("\nIMPORTANT: Correlation is not causation.")
    print("Use these results to shortlist predictors, then validate them")
    print("inside leakage-safe rolling backtests before model training.")


if __name__ == "__main__":
    main()
