"""Phase 2 (Pipeline B): Historical Alert Activity & Carrier Incident Processing and Reconciliation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path
from src.data_loader import discover_and_load_datasets


ALERT_CATEGORY_MAP = {
    "Excursion Prediction": "excursion",
    "Actual Excursion": "excursion",
    "Cooling Instability": "cooling_equipment",
    "Equipment Risk": "cooling_equipment",
    "Sensor Anomaly": "sensor_anomaly",
    "Monitoring Gap": "monitoring_gap",
}

INCIDENT_CATEGORY_MAP = {
    "Temperature excursion": "excursion",
    "Cooling instability": "cooling_equipment",
    "Delivery confirmation": "delivery_status",
}


def _ist_to_utc(series: pd.Series, offset_min: int = 330) -> pd.Series:
    return pd.to_datetime(series, errors="coerce") - pd.Timedelta(minutes=offset_min)


def _utc_to_ist(series: pd.Series, offset_min: int = 330) -> pd.Series:
    return series + pd.Timedelta(minutes=offset_min)


def process_s1_alerts(
    raw_alerts: pd.DataFrame,
    mapping_df: pd.DataFrame,
    telemetry_windows: pd.DataFrame,
    cfg: Dict[str, Any],
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Standardize S1 Alert Activity preserving full action lifecycle and summarizing SLA metrics."""
    offset_min = cfg["time"]["ist_offset_minutes"]
    ack_sla_min = cfg["quality_and_anomalies"]["critical_alert_ack_sla_min"]

    df = raw_alerts.copy()
    df["alert_id"] = df["Alert_ID"].astype("string").str.strip().str.upper()
    df["shipment_id"] = df["Shipment_ID"].astype("string").str.strip().str.upper()
    df["equipment_id"] = df["Equipment_ID"].astype("string").str.strip().str.upper()
    df["alert_type_std"] = df["Alert_Type"].astype("string").str.strip()
    df["incident_category"] = df["alert_type_std"].map(ALERT_CATEGORY_MAP).fillna("other")
    df["severity_std"] = df["Severity"].astype("string").str.strip().str.title()
    df["status_std"] = df["Status"].astype("string").str.strip().str.title()
    df["action_type_std"] = df["Action_Type"].astype("string").str.strip()
    df["assigned_to_std"] = df["Assigned_To"].astype("string").str.strip()
    df["action_by_std"] = df["Action_By"].astype("string").str.strip()
    df["investigation_notes"] = df["Investigation_Notes"].astype("string").str.strip()
    df["corrective_action"] = df["Corrective_Action"].astype("string").str.strip()
    df["predicted_risk_pct"] = pd.to_numeric(df["Predicted_Risk_Pct"], errors="coerce")

    df["created_ist"] = pd.to_datetime(df["Created_IST"], errors="coerce")
    df["created_utc"] = _ist_to_utc(df["Created_IST"], offset_min)
    df["action_ist"] = pd.to_datetime(df["Action_Time_IST"], errors="coerce")
    df["action_utc"] = _ist_to_utc(df["Action_Time_IST"], offset_min)
    df["closed_ist"] = pd.to_datetime(df["Closed_IST"], errors="coerce")
    df["closed_utc"] = _ist_to_utc(df["Closed_IST"], offset_min)

    df = df.merge(mapping_df[["shipment_id", "carrier_ref", "vehicle_id"]], on="shipment_id", how="left")
    df = df.merge(telemetry_windows, on="shipment_id", how="left")
    df["in_telemetry_window"] = (
        (df["created_utc"] >= df["telemetry_t0_utc"]) & (df["created_utc"] <= df["telemetry_t1_utc"])
    ).fillna(False)

    df = df.sort_values(["alert_id", "action_utc", "action_type_std"]).reset_index(drop=True)
    df["action_seq"] = df.groupby("alert_id").cumcount() + 1

    # Summarize complete lifecycle per Alert_ID
    summary_rows: List[Dict[str, Any]] = []
    for aid, grp in df.groupby("alert_id", sort=False):
        grp = grp.sort_values("action_utc")
        created = grp["created_utc"].iloc[0]
        ack_times = grp.loc[grp["action_type_std"] == "Acknowledged", "action_utc"]
        res_times = grp.loc[grp["action_type_std"] == "Resolved", "action_utc"]
        esc_times = grp.loc[grp["action_type_std"] == "Escalated", "action_utc"]
        ack_delay = float((ack_times.iloc[0] - created).total_seconds() / 60.0) if len(ack_times) else np.nan
        res_delay = float((res_times.iloc[0] - created).total_seconds() / 60.0) if len(res_times) else np.nan
        sev = grp["severity_std"].iloc[0]
        sla_breach = bool(sev == "Critical" and (np.isnan(ack_delay) or ack_delay > ack_sla_min))
        notes = grp["investigation_notes"].dropna().unique().tolist()
        actions = grp["corrective_action"].dropna().unique().tolist()

        summary_rows.append(
            {
                "alert_id": aid,
                "shipment_id": grp["shipment_id"].iloc[0],
                "carrier_ref": grp["carrier_ref"].iloc[0],
                "vehicle_id": grp["vehicle_id"].iloc[0],
                "equipment_id": grp["equipment_id"].iloc[0],
                "created_utc": created,
                "created_ist": grp["created_ist"].iloc[0],
                "alert_type_std": grp["alert_type_std"].iloc[0],
                "incident_category": grp["incident_category"].iloc[0],
                "severity_std": sev,
                "predicted_risk_pct_initial": grp["predicted_risk_pct"].iloc[0],
                "first_status": grp["status_std"].iloc[0],
                "latest_status": grp["status_std"].iloc[-1],
                "latest_action_utc": grp["action_utc"].iloc[-1],
                "closed_utc": grp["closed_utc"].dropna().iloc[-1] if grp["closed_utc"].notna().any() else pd.NaT,
                "n_lifecycle_events": int(len(grp)),
                "action_history": " -> ".join(grp["action_type_std"].tolist()),
                "assigned_owner": grp["assigned_to_std"].dropna().iloc[-1] if grp["assigned_to_std"].notna().any() else pd.NA,
                "ack_delay_min": round(ack_delay, 2) if not np.isnan(ack_delay) else np.nan,
                "resolution_delay_min": round(res_delay, 2) if not np.isnan(res_delay) else np.nan,
                "was_escalated": bool(len(esc_times) > 0),
                "critical_ack_sla_breach": sla_breach,
                "investigation_notes_combined": "; ".join(notes) if notes else pd.NA,
                "corrective_actions_combined": "; ".join(actions) if actions else pd.NA,
                "in_telemetry_window": bool(grp["in_telemetry_window"].iloc[0]),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values(["created_utc", "alert_id"]).reset_index(drop=True)
    # Detect potential duplicate internal alerts (same shipment + category within 120 minutes)
    summary["prev_same_ship_cat_utc"] = summary.groupby(["shipment_id", "incident_category"])["created_utc"].shift(1)
    summary["mins_since_prev_same_cat"] = (
        (summary["created_utc"] - summary["prev_same_ship_cat_utc"]).dt.total_seconds() / 60.0
    )
    summary["potential_duplicate_alert_flag"] = (summary["mins_since_prev_same_cat"] <= 120.0).fillna(False)

    keep_activity_cols = [
        "alert_id",
        "action_seq",
        "shipment_id",
        "carrier_ref",
        "vehicle_id",
        "equipment_id",
        "created_utc",
        "created_ist",
        "alert_type_std",
        "incident_category",
        "severity_std",
        "predicted_risk_pct",
        "status_std",
        "assigned_to_std",
        "action_utc",
        "action_ist",
        "action_type_std",
        "action_by_std",
        "investigation_notes",
        "corrective_action",
        "closed_utc",
        "closed_ist",
        "in_telemetry_window",
    ]
    return df[keep_activity_cols].copy(), summary


def process_s2_incidents(
    raw_incidents: pd.DataFrame,
    mapping_df: pd.DataFrame,
    telemetry_windows: pd.DataFrame,
    cfg: Dict[str, Any],
) -> pd.DataFrame:
    """Standardize S2 Carrier Incidents and attach verified shipment/vehicle metadata."""
    offset_min = cfg["time"]["ist_offset_minutes"]
    df = raw_incidents.copy()
    df["carrier_alert_id"] = df["Carrier_Alert_ID"].astype("string").str.strip().str.upper()
    df["carrier_ref"] = df["Carrier_Ref"].astype("string").str.strip().str.upper()
    df["vehicle_id"] = df["Vehicle_Ref"].astype("string").str.strip().str.upper()
    df["equipment_id"] = df["Equipment_ID"].astype("string").str.strip().str.upper()
    df["event_type_std"] = df["Event_Type"].astype("string").str.strip()
    df["incident_category"] = df["event_type_std"].map(INCIDENT_CATEGORY_MAP).fillna("other")
    df["event_details"] = df["Event_Details"].astype("string").str.strip()
    df["severity_std"] = df["Severity"].astype("string").str.strip().str.title()
    df["carrier_action_std"] = df["Carrier_Action"].astype("string").str.strip()
    df["carrier_alert_status_std"] = df["Carrier_Alert_Status"].astype("string").str.strip().str.title()

    df["event_utc"] = pd.to_datetime(df["Event_Time_UTC"], errors="coerce")
    df["event_ist"] = _utc_to_ist(df["event_utc"], offset_min)
    df["reported_utc"] = pd.to_datetime(df["Reported_UTC"], errors="coerce")
    df["reported_ist"] = _utc_to_ist(df["reported_utc"], offset_min)
    df["report_delay_min"] = (df["reported_utc"] - df["event_utc"]).dt.total_seconds() / 60.0

    df = df.merge(
        mapping_df[["shipment_id", "carrier_ref", "s2_clock_offset_min"]],
        on="carrier_ref",
        how="left",
    )
    df = df.merge(telemetry_windows, on="shipment_id", how="left")
    df["in_telemetry_window"] = (
        (df["event_utc"] >= df["telemetry_t0_utc"]) & (df["event_utc"] <= df["telemetry_t1_utc"])
    ).fillna(False)

    df = df.sort_values(["event_utc", "carrier_alert_id"]).reset_index(drop=True)
    # Flag potential duplicate/related carrier events on same carrier_ref without merging unrelated categories
    df["same_ref_count"] = df.groupby("carrier_ref")["carrier_alert_id"].transform("count")
    df["potential_duplicate_incident_flag"] = (
        df.duplicated(subset=["carrier_ref", "incident_category"], keep=False)
    )

    keep_cols = [
        "carrier_alert_id",
        "shipment_id",
        "carrier_ref",
        "vehicle_id",
        "equipment_id",
        "event_utc",
        "event_ist",
        "reported_utc",
        "reported_ist",
        "report_delay_min",
        "event_type_std",
        "incident_category",
        "event_details",
        "severity_std",
        "carrier_action_std",
        "carrier_alert_status_std",
        "in_telemetry_window",
        "same_ref_count",
        "potential_duplicate_incident_flag",
    ]
    return df[keep_cols].copy()


def reconcile_incidents(
    s1_summary: pd.DataFrame, s2_incidents: pd.DataFrame
) -> pd.DataFrame:
    """Reconcile internal S1 alerts with S2 carrier incidents preserving status conflicts."""
    reconciled_rows: List[Dict[str, Any]] = []
    matched_s1_ids = set()

    for inc in s2_incidents.itertuples(index=False):
        cand = s1_summary[
            (s1_summary["shipment_id"] == inc.shipment_id)
            & (s1_summary["incident_category"] == inc.incident_category)
        ].copy()
        if len(cand) > 0:
            cand["time_diff_min"] = (cand["created_utc"] - inc.event_utc).abs().dt.total_seconds() / 60.0
            best = cand.sort_values("time_diff_min").iloc[0]
            matched_s1_ids.add(best["alert_id"])
            status_conflict = str(best["latest_status"]) != str(inc.carrier_alert_status_std)
            reconciled_rows.append(
                {
                    "reconciliation_status": "matched_s1_s2",
                    "shipment_id": inc.shipment_id,
                    "carrier_ref": inc.carrier_ref,
                    "vehicle_id": inc.vehicle_id,
                    "equipment_id": inc.equipment_id,
                    "incident_category": inc.incident_category,
                    "s1_alert_id": best["alert_id"],
                    "s1_alert_type": best["alert_type_std"],
                    "s1_created_utc": best["created_utc"],
                    "s1_latest_status": best["latest_status"],
                    "s1_severity": best["severity_std"],
                    "s2_carrier_alert_id": inc.carrier_alert_id,
                    "s2_event_type": inc.event_type_std,
                    "s2_event_utc": inc.event_utc,
                    "s2_status": inc.carrier_alert_status_std,
                    "s2_severity": inc.severity_std,
                    "time_diff_min": round(float(best["time_diff_min"]), 2),
                    "status_conflict_flag": status_conflict,
                    "severity_conflict_flag": str(best["severity_std"]) != str(inc.severity_std),
                    "in_telemetry_window": bool(inc.in_telemetry_window or best["in_telemetry_window"]),
                }
            )
        else:
            reconciled_rows.append(
                {
                    "reconciliation_status": "s2_carrier_only",
                    "shipment_id": inc.shipment_id,
                    "carrier_ref": inc.carrier_ref,
                    "vehicle_id": inc.vehicle_id,
                    "equipment_id": inc.equipment_id,
                    "incident_category": inc.incident_category,
                    "s1_alert_id": pd.NA,
                    "s1_alert_type": pd.NA,
                    "s1_created_utc": pd.NaT,
                    "s1_latest_status": pd.NA,
                    "s1_severity": pd.NA,
                    "s2_carrier_alert_id": inc.carrier_alert_id,
                    "s2_event_type": inc.event_type_std,
                    "s2_event_utc": inc.event_utc,
                    "s2_status": inc.carrier_alert_status_std,
                    "s2_severity": inc.severity_std,
                    "time_diff_min": np.nan,
                    "status_conflict_flag": inc.incident_category == "delivery_status",
                    "severity_conflict_flag": False,
                    "in_telemetry_window": bool(inc.in_telemetry_window),
                }
            )

    # Add unmatched S1 alerts
    for al in s1_summary[~s1_summary["alert_id"].isin(matched_s1_ids)].itertuples(index=False):
        reconciled_rows.append(
            {
                "reconciliation_status": "s1_internal_only",
                "shipment_id": al.shipment_id,
                "carrier_ref": al.carrier_ref,
                "vehicle_id": al.vehicle_id,
                "equipment_id": al.equipment_id,
                "incident_category": al.incident_category,
                "s1_alert_id": al.alert_id,
                "s1_alert_type": al.alert_type_std,
                "s1_created_utc": al.created_utc,
                "s1_latest_status": al.latest_status,
                "s1_severity": al.severity_std,
                "s2_carrier_alert_id": pd.NA,
                "s2_event_type": pd.NA,
                "s2_event_utc": pd.NaT,
                "s2_status": pd.NA,
                "s2_severity": pd.NA,
                "time_diff_min": np.nan,
                "status_conflict_flag": False,
                "severity_conflict_flag": False,
                "in_telemetry_window": bool(al.in_telemetry_window),
            }
        )

    reconciled = pd.DataFrame(reconciled_rows).sort_values(
        ["shipment_id", "s2_event_utc", "s1_created_utc"], na_position="last"
    ).reset_index(drop=True)
    return reconciled


def build_equipment_vehicle_history(
    s1_summary: pd.DataFrame, s2_incidents: pd.DataFrame
) -> pd.DataFrame:
    """Prepare consolidated equipment-wise and vehicle-wise recurring incident records."""
    s1_part = s1_summary[
        [
            "vehicle_id",
            "equipment_id",
            "shipment_id",
            "created_utc",
            "alert_id",
            "alert_type_std",
            "incident_category",
            "severity_std",
            "latest_status",
            "in_telemetry_window",
        ]
    ].rename(
        columns={
            "created_utc": "event_utc",
            "alert_id": "record_id",
            "alert_type_std": "event_type",
            "latest_status": "status",
        }
    )
    s1_part["source"] = "S1_Alert_Activity"

    s2_part = s2_incidents[
        [
            "vehicle_id",
            "equipment_id",
            "shipment_id",
            "event_utc",
            "carrier_alert_id",
            "event_type_std",
            "incident_category",
            "severity_std",
            "carrier_alert_status_std",
            "in_telemetry_window",
        ]
    ].rename(
        columns={
            "carrier_alert_id": "record_id",
            "event_type_std": "event_type",
            "carrier_alert_status_std": "status",
        }
    )
    s2_part["source"] = "S2_Carrier_Incidents"

    hist = pd.concat([s1_part, s2_part], ignore_index=True)
    hist = hist.sort_values(["equipment_id", "vehicle_id", "event_utc", "source"]).reset_index(drop=True)
    hist["equipment_incident_seq"] = hist.groupby("equipment_id").cumcount() + 1
    hist["equipment_total_incidents"] = hist.groupby("equipment_id")["record_id"].transform("count")
    hist["vehicle_total_incidents"] = hist.groupby("vehicle_id")["record_id"].transform("count")
    hist["is_recurring_equipment_issue"] = hist["equipment_total_incidents"] >= 3
    return hist


def run_incident_processing(
    integrated_telemetry: pd.DataFrame | None = None,
    mapping_df: pd.DataFrame | None = None,
    config_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Execute Phase 2 Pipeline B end-to-end and save processed incident datasets."""
    cfg = load_config(config_path)
    out_dir = resolve_path(cfg["paths"]["processed_data_dir"], cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    if mapping_df is None:
        mapping_df = pd.read_csv(out_dir / "shipment_mapping.csv")
    if integrated_telemetry is None:
        integrated_telemetry = pd.read_parquet(out_dir / "integrated_telemetry.parquet")

    telemetry_windows = (
        integrated_telemetry.groupby("shipment_id")
        .agg(telemetry_t0_utc=("ts_utc", "min"), telemetry_t1_utc=("ts_utc", "max"))
        .reset_index()
    )

    tables = discover_and_load_datasets(config=cfg)["tables"]
    s1_activity, s1_summary = process_s1_alerts(tables["s1_alerts"], mapping_df, telemetry_windows, cfg)
    s2_incidents = process_s2_incidents(tables["s2_incidents"], mapping_df, telemetry_windows, cfg)
    reconciled = reconcile_incidents(s1_summary, s2_incidents)
    eq_history = build_equipment_vehicle_history(s1_summary, s2_incidents)

    s1_activity.to_csv(out_dir / "s1_alerts_processed.csv", index=False)
    s1_summary.to_csv(out_dir / "s1_alert_lifecycle_summary.csv", index=False)
    s2_incidents.to_csv(out_dir / "s2_incidents_processed.csv", index=False)
    reconciled.to_csv(out_dir / "reconciled_incidents.csv", index=False)
    eq_history.to_csv(out_dir / "equipment_vehicle_incident_history.csv", index=False)

    return {
        "s1_alerts_processed": s1_activity,
        "s1_alert_lifecycle_summary": s1_summary,
        "s2_incidents_processed": s2_incidents,
        "reconciled_incidents": reconciled,
        "equipment_vehicle_incident_history": eq_history,
    }


if __name__ == "__main__":
    res = run_incident_processing()
    print("Pipeline B complete:")
    for k, v in res.items():
        print(f"  {k}: {v.shape}")
    print("Reconciliation breakdown:", res["reconciled_incidents"]["reconciliation_status"].value_counts().to_dict())
