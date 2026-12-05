"""Automated tests for Phase 2 Pipeline B (historical alerts & carrier incidents)."""

from __future__ import annotations

from src.config import load_config
from src.data_loader import discover_and_load_datasets
from src.incident_processing import (
    build_equipment_vehicle_history,
    process_s1_alerts,
    process_s2_incidents,
    reconcile_incidents,
)
from src.preprocessing import (
    build_verified_shipment_mapping,
    clean_s1_telemetry,
    clean_s2_telemetry,
    integrate_telemetry,
)


def test_alert_lifecycle_and_reconciliation() -> None:
    cfg = load_config()
    tables = discover_and_load_datasets(config=cfg)["tables"]
    s1_clean, _ = clean_s1_telemetry(tables["s1_telemetry"], cfg)
    s2_clean, _ = clean_s2_telemetry(tables["s2_telemetry"], cfg)
    mapping = build_verified_shipment_mapping(s1_clean, s2_clean, cfg)
    integrated, _ = integrate_telemetry(s1_clean, s2_clean, mapping, cfg)

    tel_win = (
        integrated.groupby("shipment_id")
        .agg(telemetry_t0_utc=("ts_utc", "min"), telemetry_t1_utc=("ts_utc", "max"))
        .reset_index()
    )

    s1_act, s1_sum = process_s1_alerts(tables["s1_alerts"], mapping, tel_win, cfg)
    assert len(s1_act) == 257
    assert len(s1_sum) == 87

    alt001 = s1_sum[s1_sum["alert_id"] == "ALT001"].iloc[0]
    assert alt001["n_lifecycle_events"] == 7
    assert alt001["latest_status"] == "Closed"

    # Overdue critical alerts ALT006 & ALT007 should be flagged as SLA breaches
    for aid in ("ALT006", "ALT007"):
        row = s1_sum[s1_sum["alert_id"] == aid].iloc[0]
        assert bool(row["critical_ack_sla_breach"]) is True
        assert bool(row["was_escalated"]) is True

    s2_inc = process_s2_incidents(tables["s2_incidents"], mapping, tel_win, cfg)
    assert len(s2_inc) == 19
    assert s2_inc["in_telemetry_window"].all()

    reconciled = reconcile_incidents(s1_sum, s2_inc)
    assert "matched_s1_s2" in set(reconciled["reconciliation_status"])
    # Delivery confirmations preserve status conflict flag
    deliv = reconciled[reconciled["incident_category"] == "delivery_status"]
    assert len(deliv) == 5
    assert deliv["status_conflict_flag"].all()

    eq_hist = build_equipment_vehicle_history(s1_sum, s2_inc)
    assert len(eq_hist) == 87 + 19
    assert eq_hist["is_recurring_equipment_issue"].any()
