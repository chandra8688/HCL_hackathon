"""Shared Telemetry Ingestion, Persistent Alert Lifecycle, Escalation, and Live Replay Engine."""

from __future__ import annotations

import json
import threading
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import pandas as pd

from database.db import (
    generate_next_alert_id,
    get_connection,
    insert_telemetry_reading,
    query_all,
    query_one,
    reset_simulation_records,
    save_prediction_record,
    transaction,
)
from src.alert_engine import ACTIVE_STATUSES, SEVERITY_RANK, VALID_ALERT_TYPES
from src.config import load_config, resolve_path
from src.feature_engineering import _compute_shipment_causal_features
from src.risk_engine import assess_shipment_risk


SIMULATION_SCENARIOS: Dict[str, Dict[str, Any]] = {
    "SH1045 (Predictive + Fault + S2 Missing)": {"shipments": ["SH1045"], "synthetic": False},
    "SH1042 (Predictive + Excursion + Drift)": {"shipments": ["SH1042"], "synthetic": False},
    "All Held-Out Test Shipments (SH1042-SH1048)": {
        "shipments": ["SH1042", "SH1043", "SH1044", "SH1045", "SH1046", "SH1047", "SH1048"],
        "synthetic": False,
    },
    "SH1008 (S1 Monitoring Gap)": {"shipments": ["SH1008"], "synthetic": False},
    "SH1011 (Single-Tick Sensor Spike 28.5C)": {"shipments": ["SH1011"], "synthetic": False},
    "SH1009 (Cooling Malfunction RF202)": {"shipments": ["SH1009"], "synthetic": False},
    "SH1005 (Gradual Excursion)": {"shipments": ["SH1005"], "synthetic": False},
    "SH1013 (Delayed & Clock-Skewed Telemetry)": {"shipments": ["SH1013"], "synthetic": False},
    "SH1018 & SH1027 (Product Limit Overrides)": {"shipments": ["SH1018", "SH1027"], "synthetic": False},
    "All Fleet Telemetry": {"shipments": None, "synthetic": False},
    "Synthetic Lower-Temp Cooling Drop": {"shipments": ["SH1046"], "synthetic": True},
}


def _ts_str(val: Any) -> str:
    return pd.Timestamp(val).strftime("%Y-%m-%d %H:%M:%S")


def _build_causal_row_from_db(
    shipment_id: str,
    eval_ts_utc: str,
    clock_ts_utc: str,
    simulation_run_id: str,
    cfg: Dict[str, Any],
    db_path: str | Path | None = None,
) -> Optional[pd.Series]:
    """Assemble telemetry available up to clock_ts_utc and compute exact training-parity causal features."""
    ship = query_one("SELECT * FROM shipments WHERE shipment_id = ?", (shipment_id,), db_path=db_path)
    if ship is None:
        return None

    rows = query_all(
        """
        SELECT * FROM telemetry
        WHERE shipment_id = ?
          AND simulation_run_id = ?
          AND recorded_ts_utc <= ?
          AND measurement_ts_utc <= ?
        ORDER BY measurement_ts_utc ASC
        """,
        (shipment_id, simulation_run_id, clock_ts_utc, eval_ts_utc),
        db_path=db_path,
    )
    if not rows:
        return None

    tdf = pd.DataFrame(rows)
    tdf["ts_utc"] = pd.to_datetime(tdf["measurement_ts_utc"])
    tdf["rec_utc"] = pd.to_datetime(tdf["recorded_ts_utc"])

    s1 = tdf[tdf["source"] == "S1"].sort_values(["ts_utc", "rec_utc"]).drop_duplicates("ts_utc", keep="last")
    s2 = tdf[tdf["source"] == "S2"].sort_values(["ts_utc", "rec_utc"]).drop_duplicates("ts_utc", keep="last")

    # Build 10-minute timeline from earliest seen measurement up to eval_ts_utc
    t_min = tdf["ts_utc"].min()
    t_eval = pd.Timestamp(eval_ts_utc)
    if t_eval < t_min:
        t_min = t_eval
    ts_grid = pd.date_range(t_min, t_eval, freq="10min")
    if len(ts_grid) == 0 or ts_grid[-1] != t_eval:
        ts_grid = ts_grid.union(pd.DatetimeIndex([t_eval]))

    grid = pd.DataFrame(
        {
            "shipment_id": shipment_id,
            "carrier_ref": ship["carrier_ref"],
            "vehicle_id": ship["vehicle_id"],
            "product": ship["product_id"].replace("_", " ").title(),
            "min_c": float(ship["min_c"]),
            "max_c": float(ship["max_c"]),
            "ts_utc": ts_grid,
        }
    )
    # Use clean product display name from products table
    prod_row = query_one("SELECT product_name FROM products WHERE product_id = ?", (ship["product_id"],), db_path=db_path)
    if prod_row:
        grid["product"] = prod_row["product_name"]
    grid["ts_ist"] = grid["ts_utc"] + pd.Timedelta(minutes=int(cfg["time"]["ist_offset_minutes"]))

    s1_map = pd.DataFrame(
        {
            "ts_utc": s1["ts_utc"],
            "s1_rec_utc": s1["rec_utc"],
            "s1_temp_c": pd.to_numeric(s1["temp_c"], errors="coerce"),
            "s1_ambient_c": pd.to_numeric(s1["ambient_c"], errors="coerce"),
            "s1_humidity_pct": pd.to_numeric(s1["humidity_pct"], errors="coerce"),
            "s1_compressor_util_pct": pd.to_numeric(s1["compressor_util_pct"], errors="coerce"),
            "s1_speed_kmph": pd.to_numeric(s1["speed_kmph"], errors="coerce"),
            "s1_door_open": pd.to_numeric(s1["door_open"], errors="coerce"),
            "s1_is_refrigeration_fault": s1["refrigeration_status"].astype(str).str.title().eq("Fault"),
            "s1_refrigeration_status": s1["refrigeration_status"],
            "s1_arrival_delay_min": (s1["rec_utc"] - s1["ts_utc"]).dt.total_seconds() / 60.0,
        }
    )
    s2_map = pd.DataFrame(
        {
            "ts_utc": s2["ts_utc"],
            "s2_rec_utc": s2["rec_utc"],
            "s2_temp_c": pd.to_numeric(s2["temp_c"], errors="coerce"),
            "s2_ambient_c": pd.to_numeric(s2["ambient_c"], errors="coerce"),
            "s2_humidity_pct": pd.to_numeric(s2["humidity_pct"], errors="coerce"),
            "s2_compressor_util_pct": pd.to_numeric(s2["compressor_util_pct"], errors="coerce"),
            "s2_speed_kmph": pd.to_numeric(s2["speed_kmph"], errors="coerce"),
            "s2_door_open": pd.to_numeric(s2["door_open"], errors="coerce"),
            "s2_is_cooling_fault": s2["refrigeration_status"].astype(str).str.title().eq("Fault"),
            "s2_cooling_status": s2["refrigeration_status"],
            "s2_arrival_delay_min": (s2["rec_utc"] - s2["ts_utc"]).dt.total_seconds() / 60.0,
            "s2_temp_missing_flag": s2["temp_c"].isna(),
        }
    )

    merged = grid.merge(s1_map, on="ts_utc", how="left").merge(s2_map, on="ts_utc", how="left")
    # In live/replay mode, S2 temp is missing ONLY if an S2 row actually arrived with NaN Temp_C
    # (an unarrived S2 row may simply be delayed and is checked via time_since_last_s2_reading_min > 25m)
    merged["s2_temp_missing_flag"] = (
        merged["s2_temp_missing_flag"].astype("boolean").fillna(False).astype(bool)
    )
    merged["prediction_time_utc"] = merged["s1_rec_utc"].fillna(merged["s2_rec_utc"]).fillna(pd.Timestamp(clock_ts_utc))
    # Anchor target row's prediction_time_utc to the active processing clock
    merged.loc[merged["ts_utc"] == t_eval, "prediction_time_utc"] = pd.Timestamp(clock_ts_utc)

    feats = _compute_shipment_causal_features(merged, float(cfg["time"]["monitoring_gap_threshold_min"]))
    last_row = feats.iloc[-1].copy()
    # Attach status flags expected by classify_physical_anomalies
    last_row["equipment_id"] = ship["equipment_id"]
    s1_arrived = pd.notna(merged.iloc[-1]["s1_rec_utc"])
    s1_delay_vs_clock = (pd.Timestamp(clock_ts_utc) - t_eval).total_seconds() / 60.0
    last_row["s1_row_missing_flag"] = bool((not s1_arrived) and s1_delay_vs_clock > float(cfg["anomaly_detection"]["monitoring_gap_threshold_min"]))
    last_row["s2_row_missing_flag"] = False
    last_row["s1_refrigeration_status"] = merged.iloc[-1].get("s1_refrigeration_status")
    last_row["s2_cooling_status"] = merged.iloc[-1].get("s2_cooling_status")
    return last_row


def persist_alerts_from_risk(
    assessment: Dict[str, Any],
    alert_source: str,
    simulation_run_id: str | None,
    pred_threshold_pct: float,
    cfg: Dict[str, Any],
    db_path: str | Path | None = None,
) -> List[Dict[str, Any]]:
    """Create or update active alerts in DB atomically (never resets ack deadline or auto-closes on lower risk)."""
    triggered: List[tuple[str, str, str]] = []
    risk_pct = assessment.get("risk_percentage")
    lower_flag = bool(assessment.get("lower_temp_guardrail_flag"))
    actual_exc = bool(assessment.get("actual_excursion"))
    exc_conf = bool(assessment.get("excursion_sensor_conflict"))
    anom_types = set(assessment.get("detected_anomaly_types", []))
    reliability = assessment.get("data_reliability", "reliable")

    if lower_flag and not actual_exc:
        triggered.append(
            (
                "Excursion Prediction",
                "High",
                "Physical lower-temperature trend rule warns compartment may cross Min_C within 30 min (rule-based warning).",
            )
        )
    elif risk_pct is not None and risk_pct >= pred_threshold_pct and not actual_exc:
        triggered.append(
            (
                "Excursion Prediction",
                assessment["operational_severity"],
                f"Predicted 30-min excursion risk {risk_pct:.1f}% (>= {pred_threshold_pct:.0f}% threshold). "
                + "; ".join(assessment["main_contributing_factors"][:2]),
            )
        )

    if actual_exc:
        triggered.append(
            (
                "Actual Excursion",
                "Critical",
                f"Measured temperature {assessment['current_temperature']}°C violates limits "
                f"[{assessment['min_permissible_temp']}, {assessment['max_permissible_temp']}]°C.",
            )
        )
    if "sensor_anomaly" in anom_types or exc_conf:
        triggered.append(
            (
                "Sensor Anomaly",
                "High" if exc_conf else "Medium",
                "; ".join(assessment.get("anomaly_reasons") or ["Significant S1/S2 sensor disagreement or spike detected."]),
            )
        )
    if "equipment_risk" in anom_types:
        triggered.append(
            (
                "Equipment Risk",
                "Critical" if (risk_pct is not None and risk_pct >= 70.0) else "High",
                "; ".join(assessment.get("anomaly_reasons") or ["Abnormal refrigeration/compressor behavior detected."]),
            )
        )
    if "cooling_instability" in anom_types:
        triggered.append(
            (
                "Cooling Instability",
                "High" if assessment["operational_severity"] in ("High", "Critical") else "Medium",
                "; ".join(assessment.get("anomaly_reasons") or ["Repeated temperature oscillations / cooling instability."]),
            )
        )
    if "monitoring_gap" in anom_types or reliability == "unavailable":
        triggered.append(
            (
                "Monitoring Gap",
                "High" if reliability == "unavailable" else "Medium",
                "; ".join(assessment.get("anomaly_reasons") or [f"Telemetry reliability status: {reliability}."]),
            )
        )

    if not triggered:
        return []

    ts_str = _ts_str(assessment["prediction_timestamp"])
    sla_map = cfg["alert_engine"]["ack_deadlines_min"]
    out_alerts: List[Dict[str, Any]] = []

    with transaction(db_path) as conn:
        for a_type, a_sev, a_exp in triggered:
            existing = conn.execute(
                """
                SELECT * FROM alerts
                WHERE shipment_id = ? AND alert_type = ? AND source = ?
                  AND COALESCE(simulation_run_id, '') = COALESCE(?, '')
                  AND current_status IN ('Open', 'Acknowledged', 'Investigating')
                LIMIT 1
                """,
                (assessment["shipment_id"], a_type, alert_source, simulation_run_id),
            ).fetchone()

            if existing is not None:
                old_sev = existing["severity"]
                new_sev = a_sev if SEVERITY_RANK.get(a_sev, 0) > SEVERITY_RANK.get(old_sev, 0) else old_sev
                # Preserve original created_ts_utc and ack_deadline_ts_utc!
                conn.execute(
                    """
                    UPDATE alerts
                    SET severity = ?, last_updated_ts_utc = ?, predicted_risk_pct = ?,
                        anomaly_score = ?, current_temperature = ?, explanation = ?, recommended_action = ?
                    WHERE alert_id = ?
                    """,
                    (
                        new_sev,
                        ts_str,
                        risk_pct,
                        assessment.get("anomaly_score"),
                        assessment.get("current_temperature"),
                        a_exp,
                        assessment.get("recommended_action", ""),
                        existing["alert_id"],
                    ),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO alert_history (
                        alert_id, action_type, previous_status, new_status, performed_by,
                        action_ts_utc, investigation_notes, corrective_action, change_summary
                    ) VALUES (?, 'Updated', ?, ?, 'System', ?, ?, NULL, ?)
                    """,
                    (
                        existing["alert_id"],
                        existing["current_status"],
                        existing["current_status"],
                        ts_str,
                        f"Risk={risk_pct}%, Temp={assessment.get('current_temperature')}°C",
                        f"sev={old_sev}->{new_sev}",
                    ),
                )
                row_out = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (existing["alert_id"],)).fetchone()
                out_alerts.append(dict(row_out))
            else:
                aid = generate_next_alert_id(conn, alert_source)
                sla_min = int(sla_map.get(a_sev, 60))
                deadline_str = _ts_str(pd.Timestamp(ts_str) + pd.Timedelta(minutes=sla_min))
                conn.execute(
                    """
                    INSERT INTO alerts (
                        alert_id, shipment_id, vehicle_id, equipment_id, alert_type, severity, source,
                        created_ts_utc, last_updated_ts_utc, predicted_risk_pct, anomaly_score,
                        current_temperature, current_status, assigned_operator, ack_deadline_ts_utc,
                        escalation_status, escalation_level, explanation, recommended_action,
                        resolution_ts_utc, closure_ts_utc, simulation_run_id
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'Open', NULL, ?, 'Not Escalated', 0, ?, ?, NULL, NULL, ?)
                    """,
                    (
                        aid,
                        assessment["shipment_id"],
                        assessment["vehicle_id"],
                        assessment["equipment_id"],
                        a_type,
                        a_sev,
                        alert_source,
                        ts_str,
                        ts_str,
                        risk_pct,
                        assessment.get("anomaly_score"),
                        assessment.get("current_temperature"),
                        deadline_str,
                        a_exp,
                        assessment.get("recommended_action", ""),
                        simulation_run_id,
                    ),
                )
                conn.execute(
                    """
                    INSERT OR IGNORE INTO alert_history (
                        alert_id, action_type, previous_status, new_status, performed_by,
                        action_ts_utc, investigation_notes, corrective_action, change_summary
                    ) VALUES (?, 'Generated', NULL, 'Open', 'System', ?, ?, NULL, ?)
                    """,
                    (aid, ts_str, a_exp, f"severity={a_sev}"),
                )
                row_out = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (aid,)).fetchone()
                out_alerts.append(dict(row_out))
    return out_alerts


def run_db_escalation_check(
    current_time_utc: str,
    simulation_run_id: str | None = None,
    escalated_to: str = "Supervisor",
    db_path: str | Path | None = None,
) -> List[str]:
    """Check active Open alerts against acknowledgment deadlines and escalate overdue ones atomically."""
    escalated_ids: List[str] = []
    with transaction(db_path) as conn:
        if simulation_run_id is not None:
            open_rows = conn.execute(
                """
                SELECT * FROM alerts
                WHERE current_status = 'Open' AND escalation_level < 1
                  AND ack_deadline_ts_utc < ?
                  AND (simulation_run_id = ? OR source = 'live_generated')
                """,
                (current_time_utc, simulation_run_id),
            ).fetchall()
        else:
            open_rows = conn.execute(
                """
                SELECT * FROM alerts
                WHERE current_status = 'Open' AND escalation_level < 1
                  AND source = 'live_generated' AND ack_deadline_ts_utc < ?
                """,
                (current_time_utc,),
            ).fetchall()

        for row in open_rows:
            elapsed = (pd.Timestamp(current_time_utc) - pd.Timestamp(row["created_ts_utc"])).total_seconds() / 60.0
            esc_status = f"Escalated (Level 1 -> {escalated_to})"
            conn.execute(
                """
                UPDATE alerts
                SET escalation_level = 1, escalation_status = ?, last_updated_ts_utc = ?
                WHERE alert_id = ?
                """,
                (esc_status, current_time_utc, row["alert_id"]),
            )
            conn.execute(
                """
                INSERT OR IGNORE INTO alert_history (
                    alert_id, action_type, previous_status, new_status, performed_by,
                    action_ts_utc, investigation_notes, corrective_action, change_summary
                ) VALUES (?, 'Escalated', 'Open', 'Open', 'System', ?, ?, NULL, 'escalation_level=0->1')
                """,
                (
                    row["alert_id"],
                    current_time_utc,
                    f"SLA breached after {elapsed:.1f} min (deadline={row['ack_deadline_ts_utc']}); escalated to {escalated_to}",
                ),
            )
            escalated_ids.append(row["alert_id"])
    return escalated_ids


def ingest_telemetry_event(
    event: Dict[str, Any],
    runtime: Dict[str, Any],
    source_mode: str = "live",
    simulation_run_id: str = "live",
    clock_ts_utc: str | None = None,
    db_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Shared ingestion pipeline: store telemetry, compute causal features, run ML + Risk + Alert engines."""
    cfg = runtime["cfg"]
    shipment_id = str(event["shipment_id"]).strip().upper()
    ship = query_one("SELECT * FROM shipments WHERE shipment_id = ?", (shipment_id,), db_path=db_path)
    if ship is None:
        raise ValueError(f"Unknown shipment_id: {shipment_id}")

    meas_ts = _ts_str(event["measurement_ts_utc"])
    rec_ts = _ts_str(event.get("recorded_ts_utc") or event["measurement_ts_utc"])
    eval_clock = _ts_str(clock_ts_utc or rec_ts)

    # Check whether this incoming reading is out-of-order (older than latest processed measurement)
    latest_row = query_one(
        """
        SELECT MAX(measurement_ts_utc) AS max_meas FROM telemetry
        WHERE shipment_id = ? AND simulation_run_id = ?
        """,
        (shipment_id, simulation_run_id),
        db_path=db_path,
    )
    is_late_ooo = bool(latest_row and latest_row["max_meas"] and meas_ts < latest_row["max_meas"])

    with transaction(db_path) as conn:
        insert_telemetry_reading(
            conn=conn,
            shipment_id=shipment_id,
            source=str(event.get("source", "S1")).upper(),
            sensor_id=event.get("sensor_id"),
            measurement_ts_utc=meas_ts,
            recorded_ts_utc=rec_ts,
            temp_c=event.get("temp_c"),
            humidity_pct=event.get("humidity_pct"),
            ambient_c=event.get("ambient_c"),
            compressor_util_pct=event.get("compressor_util_pct"),
            door_open=event.get("door_open"),
            refrigeration_status=event.get("refrigeration_status", "Running"),
            speed_kmph=event.get("speed_kmph"),
            shipment_status=event.get("shipment_status", "In Transit"),
            quality_flags={"late_out_of_order": is_late_ooo},
            simulation_run_id=simulation_run_id,
        )

    # If delayed out-of-order reading arrived after a newer measurement, store it without rewriting past predictions
    eval_ts = latest_row["max_meas"] if (is_late_ooo and latest_row and latest_row["max_meas"]) else meas_ts
    causal_row = _build_causal_row_from_db(
        shipment_id=shipment_id,
        eval_ts_utc=eval_ts,
        clock_ts_utc=eval_clock,
        simulation_run_id=simulation_run_id,
        cfg=cfg,
        db_path=db_path,
    )
    if causal_row is None:
        raise RuntimeError(f"Failed to build causal features for {shipment_id} @ {eval_ts}")

    risk = assess_shipment_risk(
        causal_row,
        runtime["pred_bundle"],
        runtime["anom_bundle"],
        explainer=runtime.get("explainer"),
        cfg=cfg,
    )
    pred_source = "simulation" if source_mode == "simulation" else "live"
    alert_source = "simulation_generated" if source_mode == "simulation" else "live_generated"
    thresh_pct = float(runtime["pred_bundle"]["threshold"]) * 100.0

    with transaction(db_path) as conn:
        save_prediction_record(
            conn=conn,
            risk_assessment=risk,
            measurement_ts_utc=eval_ts,
            model_version=runtime["pred_bundle"]["model_name"],
            source=pred_source,
            simulation_run_id=simulation_run_id,
        )

    alerts = persist_alerts_from_risk(
        assessment=risk,
        alert_source=alert_source,
        simulation_run_id=simulation_run_id if source_mode == "simulation" else None,
        pred_threshold_pct=thresh_pct,
        cfg=cfg,
        db_path=db_path,
    )
    escalated = run_db_escalation_check(
        current_time_utc=eval_clock,
        simulation_run_id=simulation_run_id if source_mode == "simulation" else None,
        db_path=db_path,
    )
    return {
        "shipment_id": shipment_id,
        "late_out_of_order_arrival": is_late_ooo,
        "risk_assessment": risk,
        "alerts_affected": [a["alert_id"] for a in alerts],
        "escalated_alerts": escalated,
    }


def apply_alert_lifecycle_action(
    alert_id: str,
    action: str,
    actor: str,
    actor_role: str,
    notes: str = "",
    assignee: str | None = None,
    corrective_action: str = "",
    timestamp_utc: str | None = None,
    cfg: Dict[str, Any] | None = None,
    db_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Perform an authorized alert lifecycle transition inside a DB transaction."""
    cfg = cfg or load_config()
    ts_str = _ts_str(timestamp_utc or pd.Timestamp.utcnow().tz_localize(None))

    with transaction(db_path) as conn:
        row = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        if row is None:
            raise KeyError(f"Alert not found: {alert_id}")
        cur_status = row["current_status"]
        new_status = cur_status
        assigned_op = row["assigned_operator"]
        res_ts = row["resolution_ts_utc"]
        close_ts = row["closure_ts_utc"]

        if action == "acknowledge":
            if cur_status != "Open":
                raise ValueError(f"Cannot acknowledge alert from status '{cur_status}'.")
            new_status = "Acknowledged"
            if assigned_op is None:
                assigned_op = actor
            act_label = "Acknowledged"
        elif action == "assign":
            if actor_role != "Supervisor":
                raise PermissionError("Only Supervisors can assign alerts.")
            if cur_status not in ACTIVE_STATUSES:
                raise ValueError(f"Cannot assign alert in status '{cur_status}'.")
            if not assignee:
                raise ValueError("Assignee is required.")
            assigned_op = assignee
            act_label = "Assigned"
        elif action == "investigate":
            if cur_status not in ("Acknowledged", "Resolved"):
                raise ValueError(f"Alert must be Acknowledged (or Resolved to reopen) before investigating (current='{cur_status}').")
            new_status = "Investigating"
            act_label = "Reopened investigation" if cur_status == "Resolved" else "Investigation started"
        elif action == "note":
            act_label = "Note added"
        elif action == "corrective_action":
            if cur_status not in ("Acknowledged", "Investigating"):
                raise ValueError(f"Cannot record corrective action in status '{cur_status}'.")
            act_label = "Corrective action recorded"
        elif action == "resolve":
            if cur_status != "Investigating":
                raise ValueError(f"Alert must be Investigating before resolving (current='{cur_status}').")
            new_status = "Resolved"
            res_ts = ts_str
            act_label = "Resolved"
        elif action == "close":
            allowed_roles = set(cfg["alert_engine"]["authorized_close_roles"])
            if actor_role not in allowed_roles:
                raise PermissionError(f"Role '{actor_role}' is not authorized to close alerts.")
            if cur_status != "Resolved":
                raise ValueError(f"Alert must be Resolved before closing (current='{cur_status}').")
            new_status = "Closed"
            close_ts = ts_str
            act_label = "Closed"
        else:
            raise ValueError(f"Unknown alert action: {action}")

        conn.execute(
            """
            UPDATE alerts
            SET current_status = ?, assigned_operator = ?, last_updated_ts_utc = ?,
                resolution_ts_utc = ?, closure_ts_utc = ?
            WHERE alert_id = ?
            """,
            (new_status, assigned_op, ts_str, res_ts, close_ts, alert_id),
        )
        conn.execute(
            """
            INSERT INTO alert_history (
                alert_id, action_type, previous_status, new_status, performed_by,
                action_ts_utc, investigation_notes, corrective_action, change_summary
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                alert_id,
                act_label,
                cur_status,
                new_status,
                f"{actor} ({actor_role})",
                ts_str,
                notes or None,
                corrective_action or None,
                f"status={cur_status}->{new_status}; assignee={assigned_op}",
            ),
        )
        updated = conn.execute("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,)).fetchone()
        return dict(updated)


class SimulationController:
    """Manages arrival-time-ordered IoT telemetry replay with lock protection."""

    def __init__(self, runtime: Dict[str, Any], db_path: str | Path | None = None) -> None:
        self.runtime = runtime
        self.db_path = db_path
        self.lock = threading.Lock()
        self.events: List[Dict[str, Any]] = []
        self.cursor: int = 0
        self.run_id: Optional[str] = None
        self.scenario: Optional[str] = None
        self.playback_state: str = "idle"
        self.playback_speed: float = 1.0
        self.current_sim_ts_utc: Optional[str] = None
        self.shipments_in_run: List[str] = []

    def _build_event_queue(self, scenario: str) -> List[Dict[str, Any]]:
        cfg = self.runtime["cfg"]
        proc_dir = resolve_path(cfg["paths"]["processed_data_dir"], cfg)
        spec = SIMULATION_SCENARIOS.get(scenario)
        if spec is None:
            raise ValueError(f"Unknown simulation scenario: {scenario}")

        if spec["synthetic"]:
            # Controlled synthetic lower-temperature cooling drop on SH1046 (explicitly labeled synthetic)
            base_ts = pd.Timestamp("2026-11-26 06:00:00")
            temps = [4.5, 4.1, 3.6, 3.0, 2.4, 1.8, 1.4]
            evs = []
            for idx, t_val in enumerate(temps):
                ts = _ts_str(base_ts + pd.Timedelta(minutes=10 * idx))
                evs.append(
                    {
                        "shipment_id": "SH1046",
                        "source": "S1",
                        "sensor_id": "SYNTH-046",
                        "measurement_ts_utc": ts,
                        "recorded_ts_utc": ts,
                        "temp_c": t_val,
                        "humidity_pct": 52.0,
                        "ambient_c": 26.0,
                        "compressor_util_pct": 85.0,
                        "door_open": 0,
                        "refrigeration_status": "Running",
                        "speed_kmph": 40.0,
                        "shipment_status": "In Transit",
                    }
                )
            return evs

        s1 = pd.read_parquet(proc_dir / "s1_telemetry_clean.parquet")
        s2 = pd.read_parquet(proc_dir / "s2_telemetry_clean.parquet")
        mapping = pd.read_csv(proc_dir / "shipment_mapping.csv")
        s2 = s2.merge(mapping[["carrier_ref", "shipment_id", "s2_clock_offset_min"]], on="carrier_ref", how="left")

        target_ships = spec["shipments"]
        if target_ships is not None:
            s1 = s1[s1["shipment_id"].isin(target_ships)].copy()
            s2 = s2[s2["shipment_id"].isin(target_ships)].copy()

        events: List[Dict[str, Any]] = []
        for r in s1.itertuples(index=False):
            events.append(
                {
                    "shipment_id": r.shipment_id,
                    "source": "S1",
                    "sensor_id": r.sensor_id,
                    "measurement_ts_utc": _ts_str(r.ts_utc),
                    "recorded_ts_utc": _ts_str(r.rec_utc),
                    "temp_c": float(r.s1_temp_c) if pd.notna(r.s1_temp_c) else None,
                    "humidity_pct": float(r.s1_humidity_pct) if pd.notna(r.s1_humidity_pct) else None,
                    "ambient_c": float(r.s1_ambient_c) if pd.notna(r.s1_ambient_c) else None,
                    "compressor_util_pct": float(r.s1_compressor_util_pct) if pd.notna(r.s1_compressor_util_pct) else None,
                    "door_open": int(r.s1_door_open) if pd.notna(r.s1_door_open) else 0,
                    "refrigeration_status": str(r.s1_refrigeration_status),
                    "speed_kmph": float(r.s1_speed_kmph) if pd.notna(r.s1_speed_kmph) else None,
                    "shipment_status": str(r.s1_shipment_status),
                }
            )
        for r in s2.itertuples(index=False):
            off = int(r.s2_clock_offset_min) if pd.notna(r.s2_clock_offset_min) else 0
            meas = pd.Timestamp(r.s2_ts_utc_raw) - pd.Timedelta(minutes=off)
            rec = pd.Timestamp(r.s2_rec_utc_raw) - pd.Timedelta(minutes=off)
            events.append(
                {
                    "shipment_id": r.shipment_id,
                    "source": "S2",
                    "sensor_id": r.probe_id,
                    "measurement_ts_utc": _ts_str(meas),
                    "recorded_ts_utc": _ts_str(rec),
                    "temp_c": float(r.s2_temp_c) if pd.notna(r.s2_temp_c) else None,
                    "humidity_pct": float(r.s2_humidity_pct) if pd.notna(r.s2_humidity_pct) else None,
                    "ambient_c": float(r.s2_ambient_c) if pd.notna(r.s2_ambient_c) else None,
                    "compressor_util_pct": float(r.s2_compressor_util_pct) if pd.notna(r.s2_compressor_util_pct) else None,
                    "door_open": int(r.s2_door_open) if pd.notna(r.s2_door_open) else 0,
                    "refrigeration_status": str(r.s2_cooling_status),
                    "speed_kmph": float(r.s2_speed_kmph) if pd.notna(r.s2_speed_kmph) else None,
                    "shipment_status": str(r.s2_carrier_status),
                }
            )

        # Replay strictly by arrival/recorded timestamp (with S1 before S2 on exact ties)
        events.sort(key=lambda e: (e["recorded_ts_utc"], e["source"], e["shipment_id"], e["measurement_ts_utc"]))
        return events

    def start(self, scenario: str, playback_speed: float = 1.0) -> Dict[str, Any]:
        with self.lock:
            self.events = self._build_event_queue(scenario)
            self.cursor = 0
            self.scenario = scenario
            self.playback_speed = playback_speed
            self.run_id = f"sim_{uuid.uuid4().hex[:8]}"
            self.playback_state = "running"
            self.shipments_in_run = sorted({e["shipment_id"] for e in self.events})
            t0 = self.events[0]["recorded_ts_utc"] if self.events else _ts_str(pd.Timestamp.utcnow())
            self.current_sim_ts_utc = t0
            with transaction(self.db_path) as conn:
                conn.execute(
                    """
                    INSERT INTO simulation_runs (
                        simulation_run_id, start_time_utc, current_sim_ts_utc, playback_state,
                        selected_scenario, selected_shipment_id, playback_speed, processed_events_count
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, 0)
                    """,
                    (
                        self.run_id,
                        t0,
                        t0,
                        self.playback_state,
                        scenario,
                        self.shipments_in_run[0] if len(self.shipments_in_run) == 1 else None,
                        playback_speed,
                    ),
                )
            return self.status_unlocked()

    def pause(self) -> Dict[str, Any]:
        with self.lock:
            if self.run_id and self.playback_state == "running":
                self.playback_state = "paused"
                with transaction(self.db_path) as conn:
                    conn.execute(
                        "UPDATE simulation_runs SET playback_state = 'paused' WHERE simulation_run_id = ?",
                        (self.run_id,),
                    )
            return self.status_unlocked()

    def resume(self) -> Dict[str, Any]:
        with self.lock:
            if self.run_id and self.playback_state == "paused":
                self.playback_state = "running"
                with transaction(self.db_path) as conn:
                    conn.execute(
                        "UPDATE simulation_runs SET playback_state = 'running' WHERE simulation_run_id = ?",
                        (self.run_id,),
                    )
            return self.status_unlocked()

    def _check_simulation_monitoring_gaps(self, clock_ts: str) -> None:
        """Detect monitoring gaps from elapsed time without requiring an incoming reading."""
        gap_thresh = float(self.runtime["cfg"]["anomaly_detection"]["monitoring_gap_threshold_min"])
        clock_pd = pd.Timestamp(clock_ts)
        for sh in self.shipments_in_run:
            last_s1 = query_one(
                """
                SELECT measurement_ts_utc, recorded_ts_utc, shipment_status
                FROM telemetry
                WHERE shipment_id = ? AND simulation_run_id = ? AND source = 'S1'
                ORDER BY measurement_ts_utc DESC LIMIT 1
                """,
                (sh, self.run_id),
                db_path=self.db_path,
            )
            if last_s1 is None:
                continue
            # Stop expecting transport readings once shipment is legitimately Delivered
            if str(last_s1["shipment_status"]) == "Delivered":
                continue
            elapsed_min = (clock_pd - pd.Timestamp(last_s1["measurement_ts_utc"])).total_seconds() / 60.0
            if elapsed_min > gap_thresh:
                ship = query_one("SELECT * FROM shipments WHERE shipment_id = ?", (sh,), db_path=self.db_path)
                gap_assessment = {
                    "shipment_id": sh,
                    "vehicle_id": ship["vehicle_id"],
                    "equipment_id": ship["equipment_id"],
                    "product": ship["product_id"],
                    "current_temperature": None,
                    "min_permissible_temp": float(ship["min_c"]),
                    "max_permissible_temp": float(ship["max_c"]),
                    "excursion_probability": None,
                    "risk_percentage": None,
                    "operational_severity": "High",
                    "anomaly_score": None,
                    "anomaly_flag": True,
                    "detected_anomaly_types": ["monitoring_gap"],
                    "data_reliability": "unavailable",
                    "prediction_timestamp": clock_ts,
                    "main_contributing_factors": [f"No S1 reading received for {elapsed_min:.0f} min (> {gap_thresh:.0f} min threshold)."],
                    "recommended_action": "Restore sensor connectivity and verify telemetry stream",
                    "actual_excursion": False,
                    "excursion_sensor_conflict": False,
                    "lower_temp_guardrail_flag": False,
                    "anomaly_reasons": [f"S1 silence {elapsed_min:.0f} min (> {gap_thresh:.0f} min)"],
                }
                persist_alerts_from_risk(
                    assessment=gap_assessment,
                    alert_source="simulation_generated",
                    simulation_run_id=self.run_id,
                    pred_threshold_pct=float(self.runtime["pred_bundle"]["threshold"]) * 100.0,
                    cfg=self.runtime["cfg"],
                    db_path=self.db_path,
                )

    def step(self, steps: int = 1) -> Dict[str, Any]:
        with self.lock:
            if not self.run_id or not self.events:
                raise RuntimeError("No active simulation run. Call /simulation/start first.")
            processed_batch = []
            for _ in range(steps):
                if self.cursor >= len(self.events):
                    self.playback_state = "completed"
                    break
                ev = self.events[self.cursor]
                self.cursor += 1
                # Never move simulation clock backwards
                if self.current_sim_ts_utc is None or ev["recorded_ts_utc"] >= self.current_sim_ts_utc:
                    self.current_sim_ts_utc = ev["recorded_ts_utc"]

                res = ingest_telemetry_event(
                    event=ev,
                    runtime=self.runtime,
                    source_mode="simulation",
                    simulation_run_id=self.run_id,
                    clock_ts_utc=self.current_sim_ts_utc,
                    db_path=self.db_path,
                )
                self._check_simulation_monitoring_gaps(self.current_sim_ts_utc)
                processed_batch.append(
                    {
                        "shipment_id": res["shipment_id"],
                        "source": ev["source"],
                        "measurement_ts_utc": ev["measurement_ts_utc"],
                        "recorded_ts_utc": ev["recorded_ts_utc"],
                        "risk_percentage": res["risk_assessment"]["risk_percentage"],
                        "severity": res["risk_assessment"]["operational_severity"],
                        "alerts_affected": res["alerts_affected"],
                    }
                )
            if self.cursor >= len(self.events):
                self.playback_state = "completed"

            with transaction(self.db_path) as conn:
                conn.execute(
                    """
                    UPDATE simulation_runs
                    SET current_sim_ts_utc = ?, playback_state = ?, processed_events_count = ?
                    WHERE simulation_run_id = ?
                    """,
                    (self.current_sim_ts_utc, self.playback_state, self.cursor, self.run_id),
                )
            out = self.status_unlocked()
            out["last_processed"] = processed_batch
            return out

    def reset(self) -> Dict[str, Any]:
        with self.lock:
            if self.run_id:
                reset_simulation_records(self.run_id, db_path=self.db_path)
            self.events = []
            self.cursor = 0
            self.run_id = None
            self.scenario = None
            self.playback_state = "idle"
            self.current_sim_ts_utc = None
            self.shipments_in_run = []
            return self.status_unlocked()

    def status_unlocked(self) -> Dict[str, Any]:
        return {
            "simulation_run_id": self.run_id,
            "scenario": self.scenario,
            "playback_state": self.playback_state,
            "playback_speed": self.playback_speed,
            "current_sim_ts_utc": self.current_sim_ts_utc,
            "processed_events_count": self.cursor,
            "total_events_count": len(self.events),
            "available_scenarios": list(SIMULATION_SCENARIOS.keys()),
        }

    def status(self) -> Dict[str, Any]:
        with self.lock:
            return self.status_unlocked()
