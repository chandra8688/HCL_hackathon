"""Automated tests for Phase 8 Alert Management Engine (all 16 required scenarios)."""

from __future__ import annotations

import pandas as pd
import pytest

from src.alert_engine import (
    acknowledge_alert,
    assign_alert,
    check_and_escalate_overdue_alerts,
    close_alert,
    get_audit_history_df,
    init_alert_store,
    process_risk_assessment_to_alerts,
    record_corrective_action,
    resolve_alert,
    start_investigation,
)


def _base_assessment(**overrides) -> dict:
    base = {
        "shipment_id": "SH9001",
        "vehicle_id": "VH900",
        "equipment_id": "RF900",
        "product": "Vaccine A",
        "current_temperature": 5.0,
        "min_permissible_temp": 2.0,
        "max_permissible_temp": 8.0,
        "excursion_probability": 0.10,
        "risk_percentage": 10.0,
        "operational_severity": "Low",
        "anomaly_score": -0.1,
        "anomaly_flag": False,
        "detected_anomaly_types": [],
        "data_reliability": "reliable",
        "prediction_timestamp": pd.Timestamp("2026-11-25 10:00:00"),
        "main_contributing_factors": ["Stable temperature"],
        "recommended_action": "Continue routine cold-chain monitoring",
        "actual_excursion": False,
        "excursion_sensor_conflict": False,
        "lower_temp_guardrail_flag": False,
        "anomaly_reasons": [],
    }
    base.update(overrides)
    return base


def test_alert_generation_across_scenarios_1_to_9() -> None:
    store = init_alert_store()

    # 1. Normal low risk -> 0 alerts
    assert process_risk_assessment_to_alerts(store, _base_assessment()) == []

    # 2. High predicted risk -> Excursion Prediction alert
    a2 = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH2", excursion_probability=0.88, risk_percentage=88.0, operational_severity="Critical")
    )
    assert [a["alert_type"] for a in a2] == ["Excursion Prediction"]

    # 3. Actual upper violation -> Actual Excursion
    a3 = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH3", current_temperature=9.2, actual_excursion=True, operational_severity="Critical")
    )
    assert [a["alert_type"] for a in a3] == ["Actual Excursion"]

    # 4. Actual lower violation -> Actual Excursion
    a4 = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH4", current_temperature=1.2, actual_excursion=True, lower_temp_guardrail_flag=True, operational_severity="Critical")
    )
    assert [a["alert_type"] for a in a4] == ["Actual Excursion"]

    # 5. Predicted lower-temperature trend violation -> Excursion Prediction (physical rule reason)
    a5 = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH5", current_temperature=2.3, lower_temp_guardrail_flag=True, operational_severity="High")
    )
    assert a5[0]["alert_type"] == "Excursion Prediction"
    assert "rule" in a5[0]["alert_explanation"].lower()

    # 6. Sensor disagreement -> Sensor Anomaly
    a6 = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH6", detected_anomaly_types=["sensor_anomaly"], excursion_sensor_conflict=True, operational_severity="High")
    )
    assert a6[0]["alert_type"] == "Sensor Anomaly"

    # 7. Equipment malfunction -> Equipment Risk
    a7 = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH7", detected_anomaly_types=["equipment_risk"], operational_severity="High")
    )
    assert a7[0]["alert_type"] == "Equipment Risk"

    # 8. Cooling instability -> Cooling Instability
    a8 = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH8", detected_anomaly_types=["cooling_instability"], operational_severity="Medium")
    )
    assert a8[0]["alert_type"] == "Cooling Instability"

    # 9. Missing/unavailable data -> Monitoring Gap
    a9 = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH9", current_temperature=None, risk_percentage=None, excursion_probability=None, detected_anomaly_types=["monitoring_gap"], data_reliability="unavailable", operational_severity="High")
    )
    assert a9[0]["alert_type"] == "Monitoring Gap"


def test_dedup_escalation_lifecycle_and_no_auto_close_scenarios_10_to_16() -> None:
    store = init_alert_store()
    t0 = pd.Timestamp("2026-11-25 10:00:00")

    # 10. Repeated predictions for same incident -> deduplicated update (still 1 alert)
    created = process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH10", excursion_probability=0.86, risk_percentage=86.0, operational_severity="Critical", prediction_timestamp=t0)
    )
    aid = created[0]["alert_id"]
    process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH10", excursion_probability=0.91, risk_percentage=91.0, operational_severity="Critical", prediction_timestamp=t0 + pd.Timedelta(minutes=5))
    )
    assert len(store["alerts"]) == 1

    # 11. Critical alert unacknowledged > 10 min -> escalated once (not duplicated at +15 min)
    esc1 = check_and_escalate_overdue_alerts(store, t0 + pd.Timedelta(minutes=12), escalated_to="Supervisor_K")
    esc2 = check_and_escalate_overdue_alerts(store, t0 + pd.Timedelta(minutes=15), escalated_to="Supervisor_K")
    assert esc1 == [aid]
    assert esc2 == []

    # 15 (early check). Invalid transitions & unauthorized closure blocked
    with pytest.raises(ValueError):
        resolve_alert(store, aid, "Operator_A", t0 + pd.Timedelta(minutes=13))

    # 12 & 13. Acknowledge, assign, start investigation, record corrective action
    acknowledge_alert(store, aid, "Operator_A", t0 + pd.Timedelta(minutes=13))
    assign_alert(store, aid, "Operator_B", "Supervisor_K", t0 + pd.Timedelta(minutes=14))
    start_investigation(store, aid, "Operator_B", t0 + pd.Timedelta(minutes=15))
    record_corrective_action(store, aid, "Operator_B", "Adjusted evaporator setpoint", t0 + pd.Timedelta(minutes=18))

    # 16. Risk drops to Low (15%) -> alert updates but does NOT auto-close!
    process_risk_assessment_to_alerts(
        store, _base_assessment(shipment_id="SH10", excursion_probability=0.15, risk_percentage=15.0, operational_severity="Low", prediction_timestamp=t0 + pd.Timedelta(minutes=20))
    )
    assert store["alerts"][aid]["alert_status"] == "Investigating"

    # 14 & 15. Resolve, reject unauthorized role closure, then allow Supervisor closure
    resolve_alert(store, aid, "Operator_B", t0 + pd.Timedelta(minutes=25), notes="Confirmed stable")
    with pytest.raises(PermissionError):
        close_alert(store, aid, "Operator_B", "Operator", t0 + pd.Timedelta(minutes=26))
    close_alert(store, aid, "Supervisor_K", "Supervisor", t0 + pd.Timedelta(minutes=27))
    assert store["alerts"][aid]["alert_status"] == "Closed"

    audit = get_audit_history_df(store)
    assert len(audit) >= 8
    assert audit["action_performed"].iloc[0] == "Generated"
    assert audit["action_performed"].iloc[-1] == "Closed"
