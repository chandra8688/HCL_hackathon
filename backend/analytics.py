"""Phase 11.7: Database-backed Operational Analytics Calculations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from database.db import query_all
from database.import_data import get_equipment_incident_summary


def _source_clause(scope: str) -> tuple[str, list[Any]]:
    if scope == "historical":
        return "source IN ('historical_s1', 'historical_s2')", []
    if scope == "simulation":
        return "source = 'simulation_generated'", []
    if scope == "live":
        return "source = 'live_generated'", []
    return "1=1", []


def _load_filtered_alerts(
    scope: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: str | Path | None = None,
) -> pd.DataFrame:
    where_parts = []
    params: List[Any] = []
    sc_sql, sc_params = _source_clause(scope)
    where_parts.append(sc_sql)
    params.extend(sc_params)
    if start_date:
        where_parts.append("substr(created_ts_utc, 1, 10) >= ?")
        params.append(start_date)
    if end_date:
        where_parts.append("substr(created_ts_utc, 1, 10) <= ?")
        params.append(end_date)

    rows = query_all(
        f"SELECT * FROM alerts WHERE {' AND '.join(where_parts)}",
        params,
        db_path=db_path,
    )
    return pd.DataFrame(rows)


def get_analytics_summary(
    scope: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: str | Path | None = None,
) -> Dict[str, Any]:
    """Calculate summary KPIs using distinct alert IDs and valid response cohorts."""
    ship_rows = query_all("SELECT shipment_id, shipment_status FROM shipments", db_path=db_path)
    total_shipments = len(ship_rows)
    active_shipments = sum(1 for r in ship_rows if r["shipment_status"] != "Delivered")

    alerts_df = _load_filtered_alerts(scope, start_date, end_date, db_path)
    if alerts_df.empty:
        return {
            "scope": scope,
            "total_shipments": total_shipments,
            "active_shipments": active_shipments,
            "total_alerts": 0,
            "open_alerts": 0,
            "acknowledged_alerts": 0,
            "investigating_alerts": 0,
            "resolved_alerts": 0,
            "closed_alerts": 0,
            "critical_alerts": 0,
            "escalated_alerts": 0,
            "resolution_rate_pct": 0.0,
            "escalation_rate_pct": 0.0,
            "avg_acknowledgment_time_min": None,
            "avg_resolution_time_min": None,
            "recurring_equipment_count": 0,
            "severity_distribution": {},
            "alert_type_distribution": {},
        }

    total_alerts = int(alerts_df["alert_id"].nunique())
    resolved_count = int(alerts_df["current_status"].isin(["Resolved", "Closed"]).sum())
    escalated_count = int((alerts_df["escalation_level"] > 0).sum())

    # Compute ack and resolution latencies only for alerts that actually reached those states
    hist_rows = query_all(
        f"SELECT h.alert_id, h.action_type, h.action_ts_utc FROM alert_history h "
        f"JOIN alerts a ON h.alert_id = a.alert_id WHERE {_source_clause(scope)[0]}",
        db_path=db_path,
    )
    hist_df = pd.DataFrame(hist_rows)
    avg_ack = None
    avg_res = None
    if not hist_df.empty:
        created_map = alerts_df.set_index("alert_id")["created_ts_utc"].to_dict()
        ack_rows = hist_df[hist_df["action_type"] == "Acknowledged"].sort_values("action_ts_utc").drop_duplicates("alert_id")
        ack_mins = []
        for r in ack_rows.itertuples(index=False):
            c_ts = created_map.get(r.alert_id)
            if c_ts:
                diff = (pd.Timestamp(r.action_ts_utc) - pd.Timestamp(c_ts)).total_seconds() / 60.0
                if diff >= 0:
                    ack_mins.append(diff)
        if ack_mins:
            avg_ack = round(float(sum(ack_mins) / len(ack_mins)), 2)

        res_rows = hist_df[hist_df["action_type"] == "Resolved"].sort_values("action_ts_utc").drop_duplicates("alert_id")
        res_mins = []
        for r in res_rows.itertuples(index=False):
            c_ts = created_map.get(r.alert_id)
            if c_ts:
                diff = (pd.Timestamp(r.action_ts_utc) - pd.Timestamp(c_ts)).total_seconds() / 60.0
                if diff >= 0:
                    res_mins.append(diff)
        if res_mins:
            avg_res = round(float(sum(res_mins) / len(res_mins)), 2)

    eq_summary = get_equipment_incident_summary(db_path=db_path)
    recurring_cnt = sum(1 for r in eq_summary if r["maintenance_review_flag"])

    return {
        "scope": scope,
        "total_shipments": total_shipments,
        "active_shipments": active_shipments,
        "total_alerts": total_alerts,
        "open_alerts": int((alerts_df["current_status"] == "Open").sum()),
        "acknowledged_alerts": int((alerts_df["current_status"] == "Acknowledged").sum()),
        "investigating_alerts": int((alerts_df["current_status"] == "Investigating").sum()),
        "resolved_alerts": resolved_count,
        "closed_alerts": int((alerts_df["current_status"] == "Closed").sum()),
        "critical_alerts": int((alerts_df["severity"] == "Critical").sum()),
        "escalated_alerts": escalated_count,
        "resolution_rate_pct": round(resolved_count / total_alerts * 100.0, 2) if total_alerts else 0.0,
        "escalation_rate_pct": round(escalated_count / total_alerts * 100.0, 2) if total_alerts else 0.0,
        "avg_acknowledgment_time_min": avg_ack,
        "avg_resolution_time_min": avg_res,
        "recurring_equipment_count": recurring_cnt,
        "severity_distribution": alerts_df["severity"].value_counts().to_dict(),
        "alert_type_distribution": alerts_df["alert_type"].value_counts().to_dict(),
    }


def get_alert_trends(
    scope: str = "all",
    start_date: str | None = None,
    end_date: str | None = None,
    db_path: str | Path | None = None,
) -> List[Dict[str, Any]]:
    """Return daily activity counts (generated, acknowledged, resolved, critical) matching Scenario 13."""
    sc_sql, sc_params = _source_clause(scope)
    rows = query_all(
        f"""
        SELECT h.alert_id, h.action_type, substr(h.action_ts_utc, 1, 10) AS action_date, a.severity
        FROM alert_history h
        JOIN alerts a ON h.alert_id = a.alert_id
        WHERE {sc_sql}
        """,
        sc_params,
        db_path=db_path,
    )
    if not rows:
        return []
    df = pd.DataFrame(rows)
    if start_date:
        df = df[df["action_date"] >= start_date]
    if end_date:
        df = df[df["action_date"] <= end_date]
    if df.empty:
        return []

    out: List[Dict[str, Any]] = []
    for dt, grp in df.groupby("action_date", sort=True):
        gen = grp[grp["action_type"] == "Generated"]
        out.append(
            {
                "date": dt,
                "generated": int(gen["alert_id"].nunique()),
                "acknowledged": int(grp[grp["action_type"] == "Acknowledged"]["alert_id"].nunique()),
                "resolved": int(grp[grp["action_type"] == "Resolved"]["alert_id"].nunique()),
                "critical_generated": int(gen[gen["severity"] == "Critical"]["alert_id"].nunique()),
            }
        )
    return out


def get_response_times(scope: str = "all", db_path: str | Path | None = None) -> List[Dict[str, Any]]:
    """Return per-alert acknowledgment and resolution durations (excluding unresolved alerts from resolution avg)."""
    alerts_df = _load_filtered_alerts(scope=scope, db_path=db_path)
    if alerts_df.empty:
        return []
    hist_rows = query_all(
        f"SELECT h.alert_id, h.action_type, h.action_ts_utc FROM alert_history h "
        f"JOIN alerts a ON h.alert_id = a.alert_id WHERE {_source_clause(scope)[0]}",
        db_path=db_path,
    )
    hist_df = pd.DataFrame(hist_rows)
    out = []
    for r in alerts_df.itertuples(index=False):
        c_ts = pd.Timestamp(r.created_ts_utc)
        sub = hist_df[hist_df["alert_id"] == r.alert_id] if not hist_df.empty else pd.DataFrame()
        ack_sub = sub[sub["action_type"] == "Acknowledged"] if not sub.empty else pd.DataFrame()
        res_sub = sub[sub["action_type"] == "Resolved"] if not sub.empty else pd.DataFrame()
        ack_m = round((pd.Timestamp(ack_sub["action_ts_utc"].iloc[0]) - c_ts).total_seconds() / 60.0, 2) if len(ack_sub) else None
        res_m = round((pd.Timestamp(res_sub["action_ts_utc"].iloc[0]) - c_ts).total_seconds() / 60.0, 2) if len(res_sub) else None
        out.append(
            {
                "alert_id": r.alert_id,
                "shipment_id": r.shipment_id,
                "severity": r.severity,
                "alert_type": r.alert_type,
                "current_status": r.current_status,
                "ack_time_min": ack_m,
                "resolution_time_min": res_m,
            }
        )
    return out


def get_incident_reconciliation_view(db_path: str | Path | None = None) -> List[Dict[str, Any]]:
    """Return reconciled S1 internal alerts and S2 carrier incidents preserving conflicting statuses."""
    return query_all(
        """
        SELECT l.*,
               a.alert_type AS s1_alert_type, a.current_status AS s1_status, a.severity AS s1_severity, a.created_ts_utc AS s1_created_utc,
               c.event_type AS s2_event_type, c.carrier_alert_status AS s2_status, c.severity AS s2_severity, c.event_ts_utc AS s2_event_utc,
               c.carrier_ref, c.event_details, c.carrier_action
        FROM incident_links l
        LEFT JOIN alerts a ON l.s1_alert_id = a.alert_id
        LEFT JOIN historical_carrier_incidents c ON l.s2_carrier_alert_id = c.carrier_alert_id
        ORDER BY l.canonical_incident_id
        """,
        db_path=db_path,
    )
