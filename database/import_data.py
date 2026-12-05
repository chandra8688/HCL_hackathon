"""Phase 9 & 10: Idempotent Import of Processed Datasets & Historical Incident Analytics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from database.db import init_db, query_all, transaction
from src.config import load_config, resolve_path


def _ts_str(val: Any) -> str | None:
    if pd.isna(val):
        return None
    return pd.Timestamp(val).strftime("%Y-%m-%d %H:%M:%S")


def import_historical_data(
    db_path: str | Path | None = None,
    config_path: str | Path | None = None,
) -> Dict[str, int]:
    """Idempotently load products, equipment, shipments, telemetry, historical alerts, carrier incidents, and links."""
    cfg = load_config(config_path)
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"], cfg)
    resolved_db = init_db(db_path)

    integ = pd.read_parquet(proc_dir / "integrated_telemetry.parquet")
    s1_clean = pd.read_parquet(proc_dir / "s1_telemetry_clean.parquet")
    s2_clean = pd.read_parquet(proc_dir / "s2_telemetry_clean.parquet")
    mapping = pd.read_csv(proc_dir / "shipment_mapping.csv")
    s1_summary = pd.read_csv(proc_dir / "s1_alert_lifecycle_summary.csv")
    s1_activity = pd.read_csv(proc_dir / "s1_alerts_processed.csv")
    s2_incidents = pd.read_csv(proc_dir / "s2_incidents_processed.csv")
    reconciled = pd.read_csv(proc_dir / "reconciled_incidents.csv")

    counts = {
        "products": 0,
        "equipment": 0,
        "shipments": 0,
        "telemetry_rows": 0,
        "historical_s1_alerts": 0,
        "historical_alert_history": 0,
        "historical_carrier_incidents": 0,
        "incident_links": 0,
    }

    with transaction(resolved_db) as conn:
        # 1. Products (use mode/most common min_c, max_c as product default; shipment overrides preserved on shipments)
        prod_defaults = (
            integ.groupby("product")
            .agg(
                default_min_c=("min_c", lambda s: float(s.mode().iloc[0])),
                default_max_c=("max_c", lambda s: float(s.mode().iloc[0])),
            )
            .reset_index()
        )
        for row in prod_defaults.itertuples(index=False):
            pid = row.product.upper().replace(" ", "_")
            cur = conn.execute(
                "INSERT OR IGNORE INTO products (product_id, product_name, default_min_c, default_max_c) VALUES (?, ?, ?, ?)",
                (pid, row.product, row.default_min_c, row.default_max_c),
            )
            counts["products"] += cur.rowcount

        # 2. Equipment (1-to-1 with Vehicle_ID verified across datasets)
        eq_map = (
            s1_summary[["vehicle_id", "equipment_id"]]
            .drop_duplicates()
            .sort_values("equipment_id")
        )
        for row in eq_map.itertuples(index=False):
            cur = conn.execute(
                "INSERT OR IGNORE INTO equipment (equipment_id, vehicle_id, equipment_info) VALUES (?, ?, ?)",
                (row.equipment_id, row.vehicle_id, f"Refrigeration unit on {row.vehicle_id}"),
            )
            counts["equipment"] += cur.rowcount

        # 3. Shipments (with shipment-specific min_c/max_c overrides)
        ship_meta = (
            integ.groupby("shipment_id")
            .agg(
                carrier_ref=("carrier_ref", "first"),
                product=("product", "first"),
                vehicle_id=("vehicle_id", "first"),
                min_c=("min_c", "first"),
                max_c=("max_c", "first"),
                start_ts=("ts_utc", "min"),
                end_ts=("ts_utc", "max"),
                final_status=("s1_shipment_status", lambda s: s.dropna().iloc[-1] if s.notna().any() else "In Transit"),
            )
            .reset_index()
            .merge(eq_map, on="vehicle_id", how="left")
        )
        for row in ship_meta.itertuples(index=False):
            pid = row.product.upper().replace(" ", "_")
            deliv_ts = _ts_str(row.end_ts) if str(row.final_status) == "Delivered" else None
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO shipments (
                    shipment_id, carrier_ref, product_id, vehicle_id, equipment_id,
                    min_c, max_c, start_time_utc, delivery_time_utc, shipment_status
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.shipment_id,
                    row.carrier_ref,
                    pid,
                    row.vehicle_id,
                    row.equipment_id,
                    float(row.min_c),
                    float(row.max_c),
                    _ts_str(row.start_ts),
                    deliv_ts,
                    str(row.final_status),
                ),
            )
            counts["shipments"] += cur.rowcount

        # 4. Historical Telemetry (S1 and S2 preserved separately with simulation_run_id='historical')
        for row in s1_clean.itertuples(index=False):
            flags = {
                "potential_spike": bool(row.s1_is_potential_spike),
                "out_of_order_arrival": bool(row.s1_is_out_of_order_arrival),
                "implausible_reading": bool(row.s1_is_implausible_reading),
            }
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO telemetry (
                    shipment_id, source, sensor_id, measurement_ts_utc, recorded_ts_utc,
                    temp_c, humidity_pct, ambient_c, compressor_util_pct, door_open,
                    refrigeration_status, speed_kmph, shipment_status, quality_flags_json, simulation_run_id
                ) VALUES (?, 'S1', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'historical')
                """,
                (
                    row.shipment_id,
                    row.sensor_id,
                    _ts_str(row.ts_utc),
                    _ts_str(row.rec_utc),
                    float(row.s1_temp_c) if pd.notna(row.s1_temp_c) else None,
                    float(row.s1_humidity_pct) if pd.notna(row.s1_humidity_pct) else None,
                    float(row.s1_ambient_c) if pd.notna(row.s1_ambient_c) else None,
                    float(row.s1_compressor_util_pct) if pd.notna(row.s1_compressor_util_pct) else None,
                    int(row.s1_door_open) if pd.notna(row.s1_door_open) else None,
                    str(row.s1_refrigeration_status),
                    float(row.s1_speed_kmph) if pd.notna(row.s1_speed_kmph) else None,
                    str(row.s1_shipment_status),
                    json.dumps(flags),
                ),
            )
            counts["telemetry_rows"] += cur.rowcount

        s2_mapped = s2_clean.merge(mapping[["carrier_ref", "shipment_id", "s2_clock_offset_min"]], on="carrier_ref", how="left")
        for row in s2_mapped.itertuples(index=False):
            offset = int(row.s2_clock_offset_min) if pd.notna(row.s2_clock_offset_min) else 0
            meas_cal = pd.Timestamp(row.s2_ts_utc_raw) - pd.Timedelta(minutes=offset)
            rec_cal = pd.Timestamp(row.s2_rec_utc_raw) - pd.Timedelta(minutes=offset)
            flags = {
                "temp_missing": bool(row.s2_temp_missing_flag),
                "out_of_order_arrival": bool(row.s2_is_out_of_order_arrival),
                "s2_clock_offset_min": offset,
                "raw_observed_utc": _ts_str(row.s2_ts_utc_raw),
                "incident_note": str(row.s2_incident_note) if pd.notna(row.s2_incident_note) else None,
            }
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO telemetry (
                    shipment_id, source, sensor_id, measurement_ts_utc, recorded_ts_utc,
                    temp_c, humidity_pct, ambient_c, compressor_util_pct, door_open,
                    refrigeration_status, speed_kmph, shipment_status, quality_flags_json, simulation_run_id
                ) VALUES (?, 'S2', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'historical')
                """,
                (
                    row.shipment_id,
                    row.probe_id,
                    _ts_str(meas_cal),
                    _ts_str(rec_cal),
                    float(row.s2_temp_c) if pd.notna(row.s2_temp_c) else None,
                    float(row.s2_humidity_pct) if pd.notna(row.s2_humidity_pct) else None,
                    float(row.s2_ambient_c) if pd.notna(row.s2_ambient_c) else None,
                    float(row.s2_compressor_util_pct) if pd.notna(row.s2_compressor_util_pct) else None,
                    int(row.s2_door_open) if pd.notna(row.s2_door_open) else None,
                    str(row.s2_cooling_status),
                    float(row.s2_speed_kmph) if pd.notna(row.s2_speed_kmph) else None,
                    str(row.s2_carrier_status),
                    json.dumps(flags),
                ),
            )
            counts["telemetry_rows"] += cur.rowcount

        # 5. Historical S1 Alerts (preserved with source='historical_s1')
        sla_map = cfg["alert_engine"]["ack_deadlines_min"]
        for row in s1_summary.itertuples(index=False):
            created_ts = pd.Timestamp(row.created_utc)
            sla_min = int(sla_map.get(str(row.severity_std), 60))
            deadline = created_ts + pd.Timedelta(minutes=sla_min)
            res_ts = None
            res_rows = s1_activity[(s1_activity["alert_id"] == row.alert_id) & (s1_activity["action_type_std"] == "Resolved")]
            if len(res_rows) > 0:
                res_ts = _ts_str(res_rows["action_utc"].iloc[0])

            esc_rows = s1_activity[(s1_activity["alert_id"] == row.alert_id) & (s1_activity["action_type_std"] == "Escalated")]
            esc_lvl = 1 if len(esc_rows) > 0 else 0
            esc_stat = "Escalated (Historical)" if esc_lvl > 0 else "Not Escalated"

            cur = conn.execute(
                """
                INSERT OR IGNORE INTO alerts (
                    alert_id, shipment_id, vehicle_id, equipment_id, alert_type, severity, source,
                    created_ts_utc, last_updated_ts_utc, predicted_risk_pct, anomaly_score, current_temperature,
                    current_status, assigned_operator, ack_deadline_ts_utc, escalation_status, escalation_level,
                    explanation, recommended_action, resolution_ts_utc, closure_ts_utc, simulation_run_id
                ) VALUES (?, ?, ?, ?, ?, ?, 'historical_s1', ?, ?, ?, NULL, NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL)
                """,
                (
                    row.alert_id,
                    row.shipment_id,
                    row.vehicle_id,
                    row.equipment_id,
                    row.alert_type_std,
                    row.severity_std,
                    _ts_str(created_ts),
                    _ts_str(row.latest_action_utc),
                    float(row.predicted_risk_pct_initial) if pd.notna(row.predicted_risk_pct_initial) else None,
                    row.latest_status,
                    str(row.assigned_owner) if pd.notna(row.assigned_owner) else None,
                    _ts_str(deadline),
                    esc_stat,
                    esc_lvl,
                    f"Historical S1 alert ({row.alert_type_std}); in_telemetry_window={bool(row.in_telemetry_window)}",
                    str(row.corrective_actions_combined) if pd.notna(row.corrective_actions_combined) else "Review historical record",
                    res_ts,
                    _ts_str(row.closed_utc),
                ),
            )
            counts["historical_s1_alerts"] += cur.rowcount

        # 6. Historical Alert Lifecycle History
        prev_status_by_alert: Dict[str, str | None] = {}
        for row in s1_activity.sort_values(["alert_id", "action_seq"]).itertuples(index=False):
            prev_st = prev_status_by_alert.get(row.alert_id)
            prev_status_by_alert[row.alert_id] = row.status_std
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO alert_history (
                    alert_id, action_type, previous_status, new_status, performed_by,
                    action_ts_utc, investigation_notes, corrective_action, change_summary
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.alert_id,
                    row.action_type_std,
                    prev_st,
                    row.status_std,
                    row.action_by_std,
                    _ts_str(row.action_utc),
                    str(row.investigation_notes) if pd.notna(row.investigation_notes) else None,
                    str(row.corrective_action) if pd.notna(row.corrective_action) else None,
                    f"seq={int(row.action_seq)}; status={row.status_std}",
                ),
            )
            counts["historical_alert_history"] += cur.rowcount

        # 7. Historical S2 Carrier Incidents
        for row in s2_incidents.itertuples(index=False):
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO historical_carrier_incidents (
                    carrier_alert_id, carrier_ref, shipment_id, vehicle_id, equipment_id,
                    event_ts_utc, reported_ts_utc, event_type, incident_category, event_details,
                    severity, carrier_action, carrier_alert_status, in_telemetry_window
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    row.carrier_alert_id,
                    row.carrier_ref,
                    row.shipment_id,
                    row.vehicle_id,
                    row.equipment_id,
                    _ts_str(row.event_utc),
                    _ts_str(row.reported_utc),
                    row.event_type_std,
                    row.incident_category,
                    row.event_details,
                    row.severity_std,
                    row.carrier_action_std,
                    row.carrier_alert_status_std,
                    int(bool(row.in_telemetry_window)),
                ),
            )
            counts["historical_carrier_incidents"] += cur.rowcount

        # 8. Reconciled Incident Links (canonical incident IDs preserving S1 & S2 IDs and conflicts)
        for idx, row in enumerate(reconciled.itertuples(index=False), start=1):
            canon_id = f"INC{idx:04d}"
            status = "conflicting" if bool(row.status_conflict_flag) and row.reconciliation_status == "matched_s1_s2" else row.reconciliation_status
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO incident_links (
                    canonical_incident_id, reconciliation_status, shipment_id, equipment_id,
                    incident_category, s1_alert_id, s2_carrier_alert_id,
                    status_conflict_flag, severity_conflict_flag, time_diff_min
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    canon_id,
                    status,
                    row.shipment_id,
                    row.equipment_id,
                    row.incident_category,
                    str(row.s1_alert_id) if pd.notna(row.s1_alert_id) else None,
                    str(row.s2_carrier_alert_id) if pd.notna(row.s2_carrier_alert_id) else None,
                    int(bool(row.status_conflict_flag)),
                    int(bool(row.severity_conflict_flag)),
                    float(row.time_diff_min) if pd.notna(row.time_diff_min) else None,
                ),
            )
            counts["incident_links"] += cur.rowcount

    return counts


def get_equipment_incident_summary(
    window_days: int | None = None,
    min_incidents_review: int = 3,
    db_path: str | Path | None = None,
) -> List[Dict[str, Any]]:
    """Count distinct reconciled incidents per equipment/vehicle and flag recurring maintenance review."""
    links = query_all(
        """
        SELECT l.canonical_incident_id, l.equipment_id, e.vehicle_id, l.incident_category,
               l.reconciliation_status, l.s1_alert_id, l.s2_carrier_alert_id,
               a.alert_type AS s1_alert_type, a.current_status AS s1_status, a.created_ts_utc AS s1_ts,
               c.event_type AS s2_event_type, c.carrier_alert_status AS s2_status, c.event_ts_utc AS s2_ts
        FROM incident_links l
        JOIN equipment e ON l.equipment_id = e.equipment_id
        LEFT JOIN alerts a ON l.s1_alert_id = a.alert_id
        LEFT JOIN historical_carrier_incidents c ON l.s2_carrier_alert_id = c.carrier_alert_id
        """,
        db_path=db_path,
    )
    if not links:
        return []

    df = pd.DataFrame(links)
    df["incident_ts"] = pd.to_datetime(df["s2_ts"].fillna(df["s1_ts"]), errors="coerce")
    if window_days is not None and df["incident_ts"].notna().any():
        cutoff = df["incident_ts"].max() - pd.Timedelta(days=int(window_days))
        df = df[df["incident_ts"] >= cutoff]

    rows: List[Dict[str, Any]] = []
    for (eq_id, veh_id), grp in df.groupby(["equipment_id", "vehicle_id"]):
        n_total = int(grp["canonical_incident_id"].nunique())
        n_cooling = int((grp["s1_alert_type"].isin(["Cooling Instability"]) | grp["s2_event_type"].isin(["Cooling instability"])).sum())
        n_eq_risk = int((grp["s1_alert_type"] == "Equipment Risk").sum())
        n_exc = int((grp["incident_category"] == "excursion").sum())
        n_unres = int((~grp["s1_status"].isin(["Resolved", "Closed"]) & grp["s1_status"].notna()).sum() + (~grp["s2_status"].isin(["Closed"]) & grp["s2_status"].notna() & grp["s1_status"].isna()).sum())
        relevant_cnt = n_cooling + n_eq_risk + n_exc
        latest_ts = grp["incident_ts"].max()
        rows.append(
            {
                "equipment_id": eq_id,
                "vehicle_id": veh_id,
                "distinct_incidents": n_total,
                "equipment_risk_alerts": n_eq_risk,
                "cooling_instability_incidents": n_cooling,
                "excursion_incidents": n_exc,
                "unresolved_incidents": n_unres,
                "most_recent_incident_utc": latest_ts.strftime("%Y-%m-%d %H:%M:%S") if pd.notna(latest_ts) else None,
                "maintenance_review_flag": bool(relevant_cnt >= min_incidents_review),
                "review_rule_note": f"Configurable rule: >= {min_incidents_review} equipment/cooling/excursion incidents (not a failure prediction)",
            }
        )
    return sorted(rows, key=lambda r: (-r["distinct_incidents"], r["equipment_id"]))


if __name__ == "__main__":
    counts = import_historical_data()
    print("Historical import complete:", counts)
    eq_sum = get_equipment_incident_summary()
    print("Equipment summary count:", len(eq_sum), "| Top 3:", eq_sum[:3])
