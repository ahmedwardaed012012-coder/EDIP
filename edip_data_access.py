"""
EDIP Data Access Layer
Reads the normalized database created by EDIP_Unified_Database_Builder_v4.py.
Read-only: this module never changes the database.

Usage:
    from edip_data_access import EDIPDataAccess
    db = EDIPDataAccess()
    print(db.search_indicators("unemployment"))
    print(db.get_series(indicator_id=1))
"""

from pathlib import Path
import sqlite3
import json
from typing import Optional, Any


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DB_PATH = PROJECT_ROOT / "database" / "edip_unified.db"


class EDIPDataAccess:
    def __init__(self, db_path: Optional[str] = None):
        self.db_path = Path(db_path) if db_path else DEFAULT_DB_PATH
        if not self.db_path.exists():
            raise FileNotFoundError(
                f"EDIP database not found: {self.db_path}\n"
                "Make sure database/edip_unified.db exists."
            )
        self._validate_schema()

    def _connect(self):
        conn = sqlite3.connect(str(self.db_path))
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only = ON")
        return conn

    def _validate_schema(self):
        required = {
            "indicators": {"indicator_id", "indicator_code", "indicator_name", "domain", "unit", "frequency", "description"},
            "observations": {"observation_id", "indicator_id", "source_id", "observation_date", "value", "dimensions_json", "original_value"},
            "sources": {"source_id", "source_file", "source_sheet", "source_sheet_id", "source_path", "imported_at"},
        }
        with self._connect() as conn:
            for table, expected in required.items():
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,)
                ).fetchone()
                if not exists:
                    raise RuntimeError(f"Required table '{table}' is missing from {self.db_path.name}")
                actual = {r["name"] for r in conn.execute(f"PRAGMA table_info({table})")}
                missing = expected - actual
                if missing:
                    raise RuntimeError(
                        f"Table '{table}' is missing columns: {', '.join(sorted(missing))}"
                    )

    @staticmethod
    def _row_to_dict(row):
        return dict(row) if row is not None else None

    def health_check(self):
        """Return database integrity and record counts."""
        with self._connect() as conn:
            integrity = conn.execute("PRAGMA integrity_check").fetchone()[0]
            counts = {}
            for table in ("indicators", "observations", "sources", "sheet_review"):
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?",
                    (table,)
                ).fetchone()
                if exists:
                    counts[table] = conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
            domains = [
                dict(r) for r in conn.execute(
                    "SELECT domain, COUNT(*) AS indicator_count "
                    "FROM indicators GROUP BY domain ORDER BY domain"
                )
            ]
            return {
                "database": str(self.db_path),
                "integrity": integrity,
                "counts": counts,
                "domains": domains,
            }

    def search_indicators(
        self,
        query: str = "",
        domain: Optional[str] = None,
        limit: int = 50
    ):
        """Search indicator name/code/description; optionally filter by domain."""
        query = (query or "").strip()
        limit = max(1, min(int(limit), 200))
        sql = """
            SELECT i.indicator_id, i.indicator_code, i.indicator_name,
                   i.domain, i.unit, i.frequency, i.description,
                   COUNT(o.observation_id) AS observation_count,
                   MIN(o.observation_date) AS first_date,
                   MAX(o.observation_date) AS last_date
            FROM indicators i
            LEFT JOIN observations o ON o.indicator_id = i.indicator_id
            WHERE 1=1
        """
        params = []
        if query:
            like = f"%{query}%"
            sql += """ AND (
                i.indicator_name LIKE ? OR
                COALESCE(i.indicator_code, '') LIKE ? OR
                COALESCE(i.description, '') LIKE ?
            )"""
            params.extend([like, like, like])
        if domain:
            sql += " AND LOWER(i.domain) = LOWER(?)"
            params.append(domain.strip())
        sql += """
            GROUP BY i.indicator_id
            ORDER BY observation_count DESC, i.indicator_name
            LIMIT ?
        """
        params.append(limit)
        with self._connect() as conn:
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def get_indicator(self, indicator_id: int):
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM indicators WHERE indicator_id=?",
                (int(indicator_id),)
            ).fetchone()
            if not row:
                return None
            result = dict(row)
            result["observation_count"] = conn.execute(
                "SELECT COUNT(*) FROM observations WHERE indicator_id=?",
                (int(indicator_id),)
            ).fetchone()[0]
            return result

    def get_series(
        self,
        indicator_id: Optional[int] = None,
        indicator_name: Optional[str] = None,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None,
        limit: int = 1000
    ):
        """Return observations with source traceability and dimensions.

        Supply either indicator_id or indicator_name. If name matches multiple
        indicators, use search_indicators first and pass the chosen ID.
        """
        if indicator_id is None and not indicator_name:
            raise ValueError("Provide indicator_id or indicator_name.")
        limit = max(1, min(int(limit), 10000))
        with self._connect() as conn:
            if indicator_id is None:
                matches = conn.execute(
                    "SELECT indicator_id FROM indicators WHERE indicator_name LIKE ?",
                    (f"%{indicator_name.strip()}%",)
                ).fetchall()
                if len(matches) != 1:
                    return {
                        "error": "Indicator name is ambiguous or not found.",
                        "matches": [dict(r) for r in conn.execute(
                            "SELECT indicator_id, indicator_name, domain, unit "
                            "FROM indicators WHERE indicator_name LIKE ? LIMIT 50",
                            (f"%{indicator_name.strip()}%",)
                        )]
                    }
                indicator_id = matches[0]["indicator_id"]

            clauses = ["o.indicator_id=?"]
            params: list[Any] = [int(indicator_id)]
            if start_date:
                clauses.append("o.observation_date >= ?")
                params.append(str(start_date))
            if end_date:
                clauses.append("o.observation_date <= ?")
                params.append(str(end_date))
            params.append(limit)

            rows = conn.execute(f"""
                SELECT o.observation_id, o.indicator_id, i.indicator_name,
                       i.indicator_code, i.domain, i.unit, i.frequency,
                       o.observation_date, o.value, o.dimensions_json,
                       o.original_value, s.source_file, s.source_sheet,
                       s.source_path
                FROM observations o
                JOIN indicators i ON i.indicator_id=o.indicator_id
                JOIN sources s ON s.source_id=o.source_id
                WHERE {' AND '.join(clauses)}
                ORDER BY o.observation_date
                LIMIT ?
            """, params).fetchall()

        result = []
        for row in rows:
            item = dict(row)
            try:
                item["dimensions"] = json.loads(item.pop("dimensions_json") or "{}")
            except Exception:
                item["dimensions"] = {}
                item.pop("dimensions_json", None)
            result.append(item)
        return result

    def compare_indicators(self, indicator_ids: list[int], start_date=None, end_date=None):
        """Fetch multiple series; does not imply causality or comparability."""
        if not indicator_ids:
            raise ValueError("indicator_ids cannot be empty.")
        return {
            str(i): self.get_series(
                indicator_id=i, start_date=start_date, end_date=end_date
            )
            for i in indicator_ids
        }

    def summary_stats(self, indicator_id: int):
        """Basic descriptive statistics for one indicator."""
        with self._connect() as conn:
            row = conn.execute("""
                SELECT COUNT(*) AS n, MIN(value) AS min_value,
                       MAX(value) AS max_value, AVG(value) AS mean_value,
                       MIN(observation_date) AS first_date,
                       MAX(observation_date) AS last_date
                FROM observations WHERE indicator_id=?
            """, (int(indicator_id),)).fetchone()
            if not row or row["n"] == 0:
                return {"indicator_id": int(indicator_id), "observations": 0}
            return {
                "indicator_id": int(indicator_id),
                "observations": row["n"],
                "min": row["min_value"],
                "max": row["max_value"],
                "mean": row["mean_value"],
                "first_date": row["first_date"],
                "last_date": row["last_date"],
            }


if __name__ == "__main__":
    try:
        api = EDIPDataAccess()
        print("\n========== EDIP DATA ACCESS TEST ==========")
        print(json.dumps(api.health_check(), ensure_ascii=False, indent=2))
        print("\nFirst 10 indicators:")
        print(json.dumps(api.search_indicators(limit=10), ensure_ascii=False, indent=2))
    except Exception as exc:
        print("DATA ACCESS TEST FAILED:", repr(exc))
