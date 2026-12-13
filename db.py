import re
import sqlite3
from pathlib import Path
from typing import Any

DB_PATH = Path("ops.db")

FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|REPLACE|TRUNCATE|ATTACH|DETACH|PRAGMA|VACUUM)\b",
    flags=re.IGNORECASE,
)


def init_db() -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS services (
                name TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                region TEXT NOT NULL,
                error_rate_pct REAL NOT NULL,
                owner_team TEXT NOT NULL,
                tier TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS incidents (
                id TEXT PRIMARY KEY,
                service_name TEXT NOT NULL,
                severity TEXT NOT NULL,
                status TEXT NOT NULL,
                summary TEXT NOT NULL,
                assigned_to TEXT NOT NULL,
                created_at TEXT NOT NULL,
                FOREIGN KEY (service_name) REFERENCES services(name)
            );

            CREATE TABLE IF NOT EXISTS deployments (
                id TEXT PRIMARY KEY,
                service_name TEXT NOT NULL,
                version TEXT NOT NULL,
                deployed_by TEXT NOT NULL,
                deployed_at TEXT NOT NULL,
                status TEXT NOT NULL,
                FOREIGN KEY (service_name) REFERENCES services(name)
            );
            """
        )

        services = [
            ("checkout-api", "degraded", "eu-west-1", 8.4, "Payments Platform", "tier-1"),
            ("auth-service", "healthy", "global", 0.02, "Identity & Access", "tier-1"),
            ("redis-cache-eu", "down", "eu-west-1", 100.0, "Core Infrastructure", "tier-1"),
            ("invoice-worker", "healthy", "ap-south-1", 0.15, "Billing Ops", "tier-2"),
        ]
        conn.executemany(
            "INSERT OR IGNORE INTO services VALUES (?, ?, ?, ?, ?, ?)",
            services,
        )

        incidents = [
            (
                "INC-101",
                "checkout-api",
                "high",
                "open",
                "504 timeouts for EU checkout traffic after cache node reboot.",
                "Priya Nair",
                "2026-12-13T08:15:00Z",
            ),
            (
                "INC-102",
                "redis-cache-eu",
                "critical",
                "open",
                "Primary EU Redis node unreachable; failover did not trigger.",
                "Arjun Mehta",
                "2026-12-13T08:05:00Z",
            ),
            (
                "INC-098",
                "auth-service",
                "low",
                "resolved",
                "Brief token refresh latency spike during key rotation.",
                "Sneha Rao",
                "2026-12-12T14:30:00Z",
            ),
            (
                "INC-103",
                "checkout-api",
                "medium",
                "open",
                "Delayed payment confirmation webhooks for EU merchants.",
                "Priya Nair",
                "2026-12-13T08:40:00Z",
            ),
        ]
        conn.executemany(
            "INSERT OR IGNORE INTO incidents VALUES (?, ?, ?, ?, ?, ?, ?)",
            incidents,
        )

        deployments = [
            ("DEP-410", "checkout-api", "v2.14.3", "ci-bot", "2026-12-13T07:50:00Z", "succeeded"),
            ("DEP-411", "redis-cache-eu", "v7.2.5-cfg2", "Arjun Mehta", "2026-12-13T08:00:00Z", "rolled_back"),
            ("DEP-409", "auth-service", "v4.9.1", "ci-bot", "2026-12-12T14:00:00Z", "succeeded"),
        ]
        conn.executemany(
            "INSERT OR IGNORE INTO deployments VALUES (?, ?, ?, ?, ?, ?)",
            deployments,
        )
        conn.commit()


def _connect_readonly() -> sqlite3.Connection:
    ro_uri = f"{DB_PATH.resolve().as_uri()}?mode=ro"
    conn = sqlite3.connect(ro_uri, uri=True)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA query_only = ON;")
    return conn


def db_get_service_status(service_name: str) -> dict[str, Any]:
    key = service_name.strip().lower()
    with _connect_readonly() as conn:
        row = conn.execute("SELECT * FROM services WHERE name = ?", (key,)).fetchone()
        if not row:
            available = [
                r["name"]
                for r in conn.execute("SELECT name FROM services ORDER BY name").fetchall()
            ]
            return {
                "error": f"Unknown service '{service_name}'.",
                "available_services": available,
            }
        return dict(row)


def db_list_open_incidents(severity: str | None = None) -> dict[str, Any]:
    with _connect_readonly() as conn:
        if severity:
            rows = conn.execute(
                "SELECT * FROM incidents WHERE status = 'open' AND severity = ? ORDER BY created_at DESC",
                (severity.strip().lower(),),
            ).fetchall()
        else:
            rows = conn.execute(
                "SELECT * FROM incidents WHERE status = 'open' ORDER BY created_at DESC"
            ).fetchall()
        items = [dict(r) for r in rows]
        return {"count": len(items), "incidents": items}


def db_get_incident_by_id(incident_id: str) -> dict[str, Any]:
    target = incident_id.strip().upper()
    with _connect_readonly() as conn:
        row = conn.execute("SELECT * FROM incidents WHERE id = ?", (target,)).fetchone()
        if not row:
            return {"error": f"Incident '{incident_id}' not found."}
        return dict(row)


def db_run_readonly_sql(query: str, max_rows: int = 25) -> dict[str, Any]:
    cleaned = query.strip().rstrip(";").strip()
    if not cleaned:
        return {"error": "SQL query cannot be empty."}

    # Layer 1: Reject comments, stacked statements, non-SELECT, and write keywords
    if "--" in cleaned or "/*" in cleaned or ";" in cleaned:
        return {"error": "Blocked: SQL comments and multiple statements are not allowed."}
    if not re.match(r"^(SELECT|WITH)\b", cleaned, flags=re.IGNORECASE):
        return {"error": "Blocked: Only read-only SELECT queries are permitted."}
    if FORBIDDEN_SQL_PATTERN.search(cleaned):
        return {"error": "Blocked: Write, DDL, or administrative SQL keywords are forbidden."}

    # Layer 2: Execute against a true read-only SQLite connection
    try:
        with _connect_readonly() as conn:
            cursor = conn.execute(cleaned)
            rows = [dict(r) for r in cursor.fetchmany(max_rows + 1)]
            truncated = len(rows) > max_rows
            return {
                "row_count": min(len(rows), max_rows),
                "truncated": truncated,
                "rows": rows[:max_rows],
            }
    except sqlite3.Error as exc:
        return {"error": f"SQL execution error: {exc}"}