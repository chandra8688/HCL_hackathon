"""Lightweight relational database layer (SQLite demonstration mode with PostgreSQL-ready SQL)."""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
import sqlite3
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence

from src.config import get_project_root


def get_db_path(db_path: str | Path | None = None) -> Path:
    """Resolve SQLite database path relative to project root (overrideable via COLDCHAIN_DB_PATH)."""
    if db_path is not None:
        return Path(db_path)
    env_path = os.environ.get("COLDCHAIN_DB_PATH")
    if env_path:
        return Path(env_path)
    return get_project_root() / "Data" / "cold_chain.db"


def get_connection(db_path: str | Path | None = None) -> sqlite3.Connection:
    """Open a SQLite connection with foreign keys and Row factory enabled."""
    path = get_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False, timeout=15.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn


@contextmanager
def transaction(db_path: str | Path | None = None) -> Iterator[sqlite3.Connection]:
    """Context manager executing SQL inside an atomic database transaction."""
    conn = get_connection(db_path)
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def hash_password(password: str, salt: str | None = None) -> str:
    """Hash a password using salted PBKDF2-HMAC-SHA256."""
    use_salt = salt or secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), use_salt.encode("utf-8"), 100_000)
    return f"pbkdf2_sha256${use_salt}${dk.hex()}"


def verify_password(password: str, stored_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    parts = stored_hash.split("$")
    if len(parts) != 3 or parts[0] != "pbkdf2_sha256":
        return False
    expected = hash_password(password, salt=parts[1])
    return hmac.compare_digest(expected, stored_hash)


def init_db(db_path: str | Path | None = None) -> Path:
    """Initialize database tables and indexes from database/schema.sql."""
    schema_file = get_project_root() / "database" / "schema.sql"
    sql = schema_file.read_text(encoding="utf-8")
    path = get_db_path(db_path)
    with transaction(path) as conn:
        conn.executescript(sql)
    seed_default_users(path)
    return path


def is_production_env() -> bool:
    """Return True when running in a deployed cloud environment."""
    return (
        os.environ.get("COLDCHAIN_ENV", "").strip().lower() == "production"
        or bool(os.environ.get("RENDER"))
        or bool(os.environ.get("RAILWAY_ENVIRONMENT"))
    )


def seed_default_users(db_path: str | Path | None = None) -> None:
    """Insert accounts if absent. In production, passwords must come from env vars."""
    prod = is_production_env()
    account_specs = [
        ("operator1", "DEMO_OPERATOR_PASSWORD", "operator123", "Operator"),
        ("supervisor1", "DEMO_SUPERVISOR_PASSWORD", "supervisor123", "Supervisor"),
        ("quality1", "DEMO_QUALITY_PASSWORD", "quality123", "Quality"),
    ]
    with transaction(db_path) as conn:
        for username, env_var, local_default, role in account_specs:
            pwd = os.environ.get(env_var, "").strip()
            if not pwd:
                if prod:
                    # Do not expose default passwords in cloud deployments
                    continue
                pwd = local_default
            existing = conn.execute("SELECT user_id FROM users WHERE username = ?", (username,)).fetchone()
            if existing is None:
                conn.execute(
                    "INSERT INTO users (username, password_hash, role, active) VALUES (?, ?, ?, 1)",
                    (username, hash_password(pwd), role),
                )


def query_all(sql: str, params: Sequence[Any] = (), db_path: str | Path | None = None) -> List[Dict[str, Any]]:
    """Run a parameterized SELECT query and return list of dicts."""
    conn = get_connection(db_path)
    try:
        rows = conn.execute(sql, params).fetchall()
        return [dict(r) for r in rows]
    finally:
        conn.close()


def query_one(sql: str, params: Sequence[Any] = (), db_path: str | Path | None = None) -> Optional[Dict[str, Any]]:
    """Run a parameterized SELECT query and return first row as dict or None."""
    conn = get_connection(db_path)
    try:
        row = conn.execute(sql, params).fetchone()
        return dict(row) if row is not None else None
    finally:
        conn.close()


def generate_next_alert_id(conn: sqlite3.Connection, source: str) -> str:
    """Generate a unique non-historical alert ID (LIVE#### or SIM####) that never collides with ALT###."""
    prefix = "SIM" if "sim" in source.lower() else "LIVE"
    rows = conn.execute("SELECT alert_id FROM alerts WHERE alert_id LIKE ?", (f"{prefix}%",)).fetchall()
    max_num = 0
    for r in rows:
        tail = str(r["alert_id"])[len(prefix) :]
        if tail.isdigit():
            max_num = max(max_num, int(tail))
    return f"{prefix}{max_num + 1:04d}"


def insert_telemetry_reading(
    conn: sqlite3.Connection,
    shipment_id: str,
    source: str,
    sensor_id: str | None,
    measurement_ts_utc: str,
    recorded_ts_utc: str,
    temp_c: float | None,
    humidity_pct: float | None,
    ambient_c: float | None,
    compressor_util_pct: float | None,
    door_open: int | None,
    refrigeration_status: str | None,
    speed_kmph: float | None,
    shipment_status: str | None,
    quality_flags: Dict[str, Any] | None = None,
    simulation_run_id: str = "historical",
) -> None:
    """Idempotently insert a telemetry reading."""
    conn.execute(
        """
        INSERT OR IGNORE INTO telemetry (
            shipment_id, source, sensor_id, measurement_ts_utc, recorded_ts_utc,
            temp_c, humidity_pct, ambient_c, compressor_util_pct, door_open,
            refrigeration_status, speed_kmph, shipment_status, quality_flags_json, simulation_run_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            shipment_id,
            source,
            sensor_id,
            measurement_ts_utc,
            recorded_ts_utc,
            temp_c,
            humidity_pct,
            ambient_c,
            compressor_util_pct,
            door_open,
            refrigeration_status,
            speed_kmph,
            shipment_status,
            json.dumps(quality_flags or {}),
            simulation_run_id,
        ),
    )


def save_prediction_record(
    conn: sqlite3.Connection,
    risk_assessment: Dict[str, Any],
    measurement_ts_utc: str,
    model_version: str,
    source: str = "live",
    simulation_run_id: str = "live",
) -> None:
    """Persist a model prediction and risk assessment (unavailable probabilities stored as NULL)."""
    conn.execute(
        """
        INSERT OR IGNORE INTO predictions (
            shipment_id, prediction_ts_utc, measurement_ts_utc, model_version,
            excursion_probability, risk_percentage, anomaly_score, anomaly_types_json,
            operational_severity, data_reliability, actual_excursion_flag,
            excursion_conflict_flag, lower_temp_guardrail_flag,
            contributing_factors_json, recommended_action, source, simulation_run_id
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            risk_assessment["shipment_id"],
            str(risk_assessment["prediction_timestamp"]),
            measurement_ts_utc,
            model_version,
            risk_assessment.get("excursion_probability"),
            risk_assessment.get("risk_percentage"),
            risk_assessment.get("anomaly_score"),
            json.dumps(risk_assessment.get("detected_anomaly_types", [])),
            risk_assessment["operational_severity"],
            risk_assessment["data_reliability"],
            int(bool(risk_assessment.get("actual_excursion"))),
            int(bool(risk_assessment.get("excursion_sensor_conflict"))),
            int(bool(risk_assessment.get("lower_temp_guardrail_flag"))),
            json.dumps(risk_assessment.get("main_contributing_factors", [])),
            risk_assessment.get("recommended_action", ""),
            source,
            simulation_run_id,
        ),
    )


def reset_simulation_records(simulation_run_id: str | None = None, db_path: str | Path | None = None) -> Dict[str, int]:
    """Delete only simulation-generated records without touching historical data or live operational alerts."""
    with transaction(db_path) as conn:
        if simulation_run_id:
            a_ids = [
                r["alert_id"]
                for r in conn.execute(
                    "SELECT alert_id FROM alerts WHERE source = 'simulation_generated' AND simulation_run_id = ?",
                    (simulation_run_id,),
                ).fetchall()
            ]
            for aid in a_ids:
                conn.execute("DELETE FROM alert_history WHERE alert_id = ?", (aid,))
            del_a = conn.execute(
                "DELETE FROM alerts WHERE source = 'simulation_generated' AND simulation_run_id = ?",
                (simulation_run_id,),
            ).rowcount
            del_p = conn.execute(
                "DELETE FROM predictions WHERE source = 'simulation' AND simulation_run_id = ?",
                (simulation_run_id,),
            ).rowcount
            del_t = conn.execute(
                "DELETE FROM telemetry WHERE simulation_run_id = ?",
                (simulation_run_id,),
            ).rowcount
            del_s = conn.execute(
                "DELETE FROM simulation_runs WHERE simulation_run_id = ?",
                (simulation_run_id,),
            ).rowcount
        else:
            a_ids = [
                r["alert_id"]
                for r in conn.execute("SELECT alert_id FROM alerts WHERE source = 'simulation_generated'").fetchall()
            ]
            for aid in a_ids:
                conn.execute("DELETE FROM alert_history WHERE alert_id = ?", (aid,))
            del_a = conn.execute("DELETE FROM alerts WHERE source = 'simulation_generated'").rowcount
            del_p = conn.execute("DELETE FROM predictions WHERE source = 'simulation'").rowcount
            del_t = conn.execute("DELETE FROM telemetry WHERE simulation_run_id != 'historical' AND simulation_run_id != 'live'").rowcount
            del_s = conn.execute("DELETE FROM simulation_runs").rowcount
    return {"alerts_deleted": del_a, "predictions_deleted": del_p, "telemetry_deleted": del_t, "runs_deleted": del_s}
