"""Read-only SQL retrieval tool over the HTTP metrics SQLite database."""
import json
import os
import sqlite3
from pathlib import Path

from langchain_core.tools import tool

from guardrails import MAX_SQL_ROWS, validate_readonly_sql

ROOT = Path(__file__).resolve().parent.parent
DB_PATH = ROOT / "data" / "http_metrics.db"

DB_SCHEMA_TEXT = """Tables in http_metrics.db (SQLite, read-only):
1. status_codes(code INTEGER PK, reason_phrase TEXT, category TEXT, rfc_ref TEXT, retryable INTEGER, description TEXT)
   - category in ('2xx','3xx','4xx','5xx'); retryable is 0 or 1.
2. services(service_id INTEGER PK, name TEXT UNIQUE, team TEXT, environment TEXT, sla_target_pct REAL)
   - services: public-api, auth-gateway, billing-service, eu-content-proxy, legacy-redirect.
3. incident_logs(log_id INTEGER PK, service_id INTEGER FK->services.service_id, status_code INTEGER FK->status_codes.code, occurred_at TEXT 'YYYY-MM-DD', request_count INTEGER, avg_latency_ms REAL, resolution_note TEXT)
"""


def get_db_schema() -> str:
    return DB_SCHEMA_TEXT


def run_readonly_sql(query: str, db_path: Path = DB_PATH) -> dict:
    """Validate and execute a single read-only SQL query against SQLite."""
    max_rows = int(os.getenv("SQL_MAX_ROWS", str(MAX_SQL_ROWS)))
    ok, safe_or_err = validate_readonly_sql(query, max_rows=max_rows)
    if not ok:
        return {
            "source_type": "sql",
            "query": query,
            "error": safe_or_err,
            "rows": [],
            "columns": [],
        }

    if not db_path.exists():
        return {
            "source_type": "sql",
            "query": safe_or_err,
            "error": f"Database not found at {db_path}. Run `python sql/init_db.py` first.",
            "rows": [],
            "columns": [],
        }

    uri = f"file:{db_path.as_posix()}?mode=ro"
    conn = None
    try:
        conn = sqlite3.connect(uri, uri=True, timeout=5.0)
        conn.row_factory = sqlite3.Row
        cursor = conn.execute(safe_or_err)
        rows = [dict(r) for r in cursor.fetchmany(max_rows)]
        columns = [d[0] for d in (cursor.description or [])]
        return {
            "source_type": "sql",
            "query": safe_or_err,
            "columns": columns,
            "row_count": len(rows),
            "rows": rows,
        }
    except sqlite3.Error as exc:
        return {
            "source_type": "sql",
            "query": safe_or_err,
            "error": f"SQLite error: {exc}",
            "rows": [],
            "columns": [],
        }
    finally:
        if conn is not None:
            conn.close()


@tool
def sql_query(query: str) -> str:
    """Execute a read-only SQLite SELECT query on http_metrics.db (tables: status_codes, services, incident_logs). Supports JOIN, WHERE, GROUP BY, aggregations."""
    result = run_readonly_sql(query)
    return json.dumps(result, ensure_ascii=False)
