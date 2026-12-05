"""Phase 8: Rule-Based Alert Management Engine, Lifecycle State Machine, Escalation, and Audit Log."""

from __future__ import annotations

from typing import Any, Dict, List

import pandas as pd

from src.config import load_config


VALID_ALERT_TYPES = {
    "Excursion Prediction",
    "Actual Excursion",
    "Sensor Anomaly",
    "Equipment Risk",
    "Cooling Instability",
    "Monitoring Gap",
}
ACTIVE_STATUSES = {"Open", "Acknowledged", "Investigating"}
SEVERITY_RANK = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}


def init_alert_store() -> Dict[str, Any]:
    """Initialize a simple in-memory alert store and append-only audit log."""
    return {"alerts": {}, "audit_log": [], "counter": 0}


def _to_ts(val: Any) -> pd.Timestamp:
    return pd.Timestamp(val)


def _record_audit(
    store: Dict[str, Any],
    alert_id: str,
    prev_status: str | None,
    new_status: str,
    action_performed: str,
    performed_by: str,
    action_timestamp: Any,
    notes: str = "",
    corrective_action: str = "",
) -> None:
    store["audit_log"].append(
        {
            "alert_id": alert_id,
            "previous_status": prev_status,
            "new_status": new_status,
            "action_performed": action_performed,
            "performed_by": performed_by,
            "action_timestamp": _to_ts(action_timestamp),
            "notes": notes,
            "corrective_action": corrective_action,
        }
    )


def create_alert(
    store: Dict[str, Any],
    shipment_id: str,
    vehicle_id: str,
    equipment_id: str,
    alert_type: str,
    severity: str,
    created_timestamp: Any,
    predicted_risk_percentage: float | None,
    anomaly_score: float | None,
    current_temperature: float | None,
    product_limits: Dict[str, float | None],
    alert_explanation: str,
    recommended_action: str,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Create a new alert with unique ID, SLA deadline, and initial audit entry."""
    if alert_type not in VALID_ALERT_TYPES:
        raise ValueError(f"Unsupported alert_type: {alert_type}")
    cfg = cfg or load_config()
    sla_min = int(cfg["alert_engine"]["ack_deadlines_min"].get(severity, 60))

    store["counter"] += 1
    alert_id = f"ALT{store['counter']:04d}"
    created_ts = _to_ts(created_timestamp)
    deadline = created_ts + pd.Timedelta(minutes=sla_min)

    alert = {
        "alert_id": alert_id,
        "shipment_id": shipment_id,
        "vehicle_id": vehicle_id,
        "equipment_id": equipment_id,
        "alert_type": alert_type,
        "severity": severity,
        "created_timestamp": created_ts,
        "latest_updated_timestamp": created_ts,
        "predicted_risk_percentage": predicted_risk_percentage,
        "anomaly_score": anomaly_score,
        "current_temperature": current_temperature,
        "product_limits": dict(product_limits),
        "alert_status": "Open",
        "assigned_operator": None,
        "alert_explanation": alert_explanation,
        "recommended_action": recommended_action,
        "acknowledgment_deadline": deadline,
        "escalation_status": "Not Escalated",
        "escalation_level": 0,
    }
    store["alerts"][alert_id] = alert
    _record_audit(
        store=store,
        alert_id=alert_id,
        prev_status=None,
        new_status="Open",
        action_performed="Generated",
        performed_by="System",
        action_timestamp=created_ts,
        notes=alert_explanation,
    )
    return alert


def update_alert(
    store: Dict[str, Any],
    alert_id: str,
    updated_timestamp: Any,
    new_severity: str,
    predicted_risk_percentage: float | None,
    anomaly_score: float | None,
    current_temperature: float | None,
    alert_explanation: str,
    recommended_action: str,
) -> Dict[str, Any]:
    """Update an active alert dynamically without erasing creation time, ownership, or closing on lower risk."""
    alert = store["alerts"][alert_id]
    if alert["alert_status"] in ("Resolved", "Closed"):
        raise ValueError(f"Cannot update non-active alert {alert_id} (status={alert['alert_status']}).")

    upd_ts = _to_ts(updated_timestamp)
    old_sev = alert["severity"]
    # Escalate severity when justified, never downgrade or auto-close when risk drops
    if SEVERITY_RANK.get(new_severity, 0) > SEVERITY_RANK.get(old_sev, 0):
        alert["severity"] = new_severity

    alert["latest_updated_timestamp"] = upd_ts
    alert["predicted_risk_percentage"] = predicted_risk_percentage
    alert["anomaly_score"] = anomaly_score
    alert["current_temperature"] = current_temperature
    alert["alert_explanation"] = alert_explanation
    alert["recommended_action"] = recommended_action

    _record_audit(
        store=store,
        alert_id=alert_id,
        prev_status=alert["alert_status"],
        new_status=alert["alert_status"],
        action_performed="Updated",
        performed_by="System",
        action_timestamp=upd_ts,
        notes=f"Risk={predicted_risk_percentage}%, Temp={current_temperature}°C, Sev={alert['severity']}",
    )
    return alert


def find_active_alert(store: Dict[str, Any], shipment_id: str, alert_type: str) -> Dict[str, Any] | None:
    """Return active alert for (shipment_id, alert_type) if one exists."""
    for alert in store["alerts"].values():
        if (
            alert["shipment_id"] == shipment_id
            and alert["alert_type"] == alert_type
            and alert["alert_status"] in ACTIVE_STATUSES
        ):
            return alert
    return None


def acknowledge_alert(
    store: Dict[str, Any], alert_id: str, operator: str, timestamp: Any, notes: str = ""
) -> Dict[str, Any]:
    """Transition Open -> Acknowledged."""
    alert = store["alerts"][alert_id]
    prev = alert["alert_status"]
    if prev != "Open":
        raise ValueError(f"Alert {alert_id} cannot be acknowledged from status '{prev}'.")
    ts = _to_ts(timestamp)
    alert["alert_status"] = "Acknowledged"
    alert["latest_updated_timestamp"] = ts
    if alert["assigned_operator"] is None:
        alert["assigned_operator"] = operator
    _record_audit(store, alert_id, prev, "Acknowledged", "Acknowledged", operator, ts, notes=notes)
    return alert


def assign_alert(
    store: Dict[str, Any], alert_id: str, assignee: str, assigned_by: str, timestamp: Any, notes: str = ""
) -> Dict[str, Any]:
    """Assign an active alert to an operator (recorded as an explicit audit action)."""
    alert = store["alerts"][alert_id]
    status = alert["alert_status"]
    if status not in ACTIVE_STATUSES:
        raise ValueError(f"Alert {alert_id} cannot be assigned in status '{status}'.")
    ts = _to_ts(timestamp)
    alert["assigned_operator"] = assignee
    alert["latest_updated_timestamp"] = ts
    _record_audit(
        store,
        alert_id,
        status,
        status,
        "Assigned",
        assigned_by,
        ts,
        notes=notes or f"Assigned to {assignee}",
    )
    return alert


def start_investigation(
    store: Dict[str, Any], alert_id: str, operator: str, timestamp: Any, notes: str = ""
) -> Dict[str, Any]:
    """Transition Acknowledged -> Investigating."""
    alert = store["alerts"][alert_id]
    prev = alert["alert_status"]
    if prev != "Acknowledged":
        raise ValueError(f"Alert {alert_id} must be Acknowledged before investigation (current='{prev}').")
    ts = _to_ts(timestamp)
    alert["alert_status"] = "Investigating"
    alert["latest_updated_timestamp"] = ts
    _record_audit(store, alert_id, prev, "Investigating", "Investigation started", operator, ts, notes=notes)
    return alert


def record_corrective_action(
    store: Dict[str, Any],
    alert_id: str,
    operator: str,
    corrective_action: str,
    timestamp: Any,
    notes: str = "",
) -> Dict[str, Any]:
    """Log corrective action while alert is under investigation."""
    alert = store["alerts"][alert_id]
    status = alert["alert_status"]
    if status not in ("Acknowledged", "Investigating"):
        raise ValueError(f"Cannot record corrective action in status '{status}'.")
    ts = _to_ts(timestamp)
    alert["latest_updated_timestamp"] = ts
    _record_audit(
        store,
        alert_id,
        status,
        status,
        "Corrective action recorded",
        operator,
        ts,
        notes=notes,
        corrective_action=corrective_action,
    )
    return alert


def resolve_alert(
    store: Dict[str, Any],
    alert_id: str,
    operator: str,
    timestamp: Any,
    notes: str = "",
    corrective_action: str = "",
) -> Dict[str, Any]:
    """Transition Investigating -> Resolved."""
    alert = store["alerts"][alert_id]
    prev = alert["alert_status"]
    if prev != "Investigating":
        raise ValueError(f"Alert {alert_id} must be Investigating before resolving (current='{prev}').")
    ts = _to_ts(timestamp)
    alert["alert_status"] = "Resolved"
    alert["latest_updated_timestamp"] = ts
    _record_audit(
        store, alert_id, prev, "Resolved", "Resolved", operator, ts, notes=notes, corrective_action=corrective_action
    )
    return alert


def close_alert(
    store: Dict[str, Any],
    alert_id: str,
    actor: str,
    actor_role: str,
    timestamp: Any,
    notes: str = "",
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Transition Resolved -> Closed; requires an authorized supervisor/quality role."""
    cfg = cfg or load_config()
    allowed_roles = set(cfg["alert_engine"]["authorized_close_roles"])
    if actor_role not in allowed_roles:
        raise PermissionError(f"Role '{actor_role}' is not authorized to close alerts. Allowed: {sorted(allowed_roles)}")
    alert = store["alerts"][alert_id]
    prev = alert["alert_status"]
    if prev != "Resolved":
        raise ValueError(f"Alert {alert_id} must be Resolved before closing (current='{prev}').")
    ts = _to_ts(timestamp)
    alert["alert_status"] = "Closed"
    alert["latest_updated_timestamp"] = ts
    _record_audit(store, alert_id, prev, "Closed", "Closed", f"{actor} ({actor_role})", ts, notes=notes)
    return alert


def escalate_alert(
    store: Dict[str, Any],
    alert_id: str,
    escalated_to: str,
    timestamp: Any,
    level: int = 1,
    notes: str = "",
) -> Dict[str, Any]:
    """Escalate an unacknowledged alert while preventing duplicate notifications for the same level."""
    alert = store["alerts"][alert_id]
    if alert["alert_status"] != "Open":
        raise ValueError(f"Only Open unacknowledged alerts can escalate (current='{alert['alert_status']}').")
    if alert["escalation_level"] >= level:
        return alert  # Prevent repeated escalation notifications at the same level

    ts = _to_ts(timestamp)
    alert["escalation_level"] = level
    alert["escalation_status"] = f"Escalated (Level {level} -> {escalated_to})"
    alert["latest_updated_timestamp"] = ts
    _record_audit(
        store,
        alert_id,
        "Open",
        "Open",
        "Escalated",
        "System",
        ts,
        notes=notes or f"SLA breached; escalated to {escalated_to}",
    )
    return alert


def check_and_escalate_overdue_alerts(
    store: Dict[str, Any],
    current_time: Any,
    escalated_to: str = "Supervisor",
) -> List[str]:
    """Check all Open alerts against acknowledgment deadlines using simulated or live current_time."""
    now = _to_ts(current_time)
    escalated_ids: List[str] = []
    for aid, alert in store["alerts"].items():
        if alert["alert_status"] == "Open" and now > alert["acknowledgment_deadline"]:
            if alert["escalation_level"] < 1:
                elapsed = (now - alert["created_timestamp"]).total_seconds() / 60.0
                escalate_alert(
                    store,
                    aid,
                    escalated_to=escalated_to,
                    timestamp=now,
                    level=1,
                    notes=f"Unacknowledged for {elapsed:.1f} min (deadline={alert['acknowledgment_deadline']})",
                )
                escalated_ids.append(aid)
    return escalated_ids


def process_risk_assessment_to_alerts(
    store: Dict[str, Any],
    assessment: Dict[str, Any],
    prediction_threshold_pct: float | None = None,
    cfg: Dict[str, Any] | None = None,
) -> List[Dict[str, Any]]:
    """Generate or deduplicate/update alerts from a Phase 7 risk assessment."""
    cfg = cfg or load_config()
    if prediction_threshold_pct is None:
        prediction_threshold_pct = float(cfg["prediction"]["default_probability_threshold"]) * 100.0
    triggered: List[Tuple[str, str, str]] = []  # (alert_type, severity, explanation)

    risk_pct = assessment.get("risk_percentage")
    lower_flag = bool(assessment.get("lower_temp_guardrail_flag"))
    actual_exc = bool(assessment.get("actual_excursion"))
    exc_conf = bool(assessment.get("excursion_sensor_conflict"))
    anom_types = set(assessment.get("detected_anomaly_types", []))
    reliability = assessment.get("data_reliability", "reliable")

    # 1. Excursion Prediction (ML probability OR physical lower-temp trend guardrail)
    if lower_flag and not actual_exc:
        triggered.append(
            (
                "Excursion Prediction",
                "High",
                "Physical lower-temperature trend rule warns compartment may cross Min_C within 30 min (rule-based warning).",
            )
        )
    elif risk_pct is not None and risk_pct >= prediction_threshold_pct and not actual_exc:
        triggered.append(
            (
                "Excursion Prediction",
                assessment["operational_severity"],
                f"Predicted 30-min excursion risk {risk_pct:.1f}% (>= {prediction_threshold_pct:.0f}% threshold). "
                + "; ".join(assessment["main_contributing_factors"][:2]),
            )
        )

    # 2. Actual Excursion
    if actual_exc:
        triggered.append(
            (
                "Actual Excursion",
                "Critical",
                f"Measured temperature {assessment['current_temperature']}°C violates limits "
                f"[{assessment['min_permissible_temp']}, {assessment['max_permissible_temp']}]°C.",
            )
        )

    # 3. Sensor Anomaly
    if "sensor_anomaly" in anom_types or exc_conf:
        sev = "High" if exc_conf else "Medium"
        triggered.append(
            (
                "Sensor Anomaly",
                sev,
                "; ".join(assessment.get("anomaly_reasons") or ["Significant S1/S2 sensor disagreement or spike detected."]),
            )
        )

    # 4. Equipment Risk
    if "equipment_risk" in anom_types:
        triggered.append(
            (
                "Equipment Risk",
                "Critical" if (risk_pct is not None and risk_pct >= 70.0) else "High",
                "; ".join(assessment.get("anomaly_reasons") or ["Abnormal refrigeration/compressor behavior detected."]),
            )
        )

    # 5. Cooling Instability
    if "cooling_instability" in anom_types:
        triggered.append(
            (
                "Cooling Instability",
                "High" if assessment["operational_severity"] in ("High", "Critical") else "Medium",
                "; ".join(assessment.get("anomaly_reasons") or ["Repeated temperature oscillations / cooling instability."]),
            )
        )

    # 6. Monitoring Gap
    if "monitoring_gap" in anom_types or reliability == "unavailable":
        triggered.append(
            (
                "Monitoring Gap",
                "High" if reliability == "unavailable" else "Medium",
                "; ".join(assessment.get("anomaly_reasons") or [f"Telemetry data reliability status: {reliability}."]),
            )
        )

    results: List[Dict[str, Any]] = []
    limits = {
        "min_c": assessment.get("min_permissible_temp"),
        "max_c": assessment.get("max_permissible_temp"),
    }
    ts = assessment["prediction_timestamp"]

    for a_type, a_sev, a_exp in triggered:
        existing = find_active_alert(store, assessment["shipment_id"], a_type)
        if existing is not None:
            updated = update_alert(
                store=store,
                alert_id=existing["alert_id"],
                updated_timestamp=ts,
                new_severity=a_sev,
                predicted_risk_percentage=risk_pct,
                anomaly_score=assessment.get("anomaly_score"),
                current_temperature=assessment.get("current_temperature"),
                alert_explanation=a_exp,
                recommended_action=assessment["recommended_action"],
            )
            results.append(updated)
        else:
            created = create_alert(
                store=store,
                shipment_id=assessment["shipment_id"],
                vehicle_id=assessment["vehicle_id"],
                equipment_id=assessment["equipment_id"],
                alert_type=a_type,
                severity=a_sev,
                created_timestamp=ts,
                predicted_risk_percentage=risk_pct,
                anomaly_score=assessment.get("anomaly_score"),
                current_temperature=assessment.get("current_temperature"),
                product_limits=limits,
                alert_explanation=a_exp,
                recommended_action=assessment["recommended_action"],
                cfg=cfg,
            )
            results.append(created)
    return results


def get_alerts_df(store: Dict[str, Any]) -> pd.DataFrame:
    """Return current alert table as a DataFrame."""
    return pd.DataFrame(list(store["alerts"].values()))


def get_audit_history_df(store: Dict[str, Any]) -> pd.DataFrame:
    """Return append-only audit log as a DataFrame."""
    return pd.DataFrame(store["audit_log"])
