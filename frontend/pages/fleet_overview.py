"""Fleet Overview dashboard page (Phase 12.3)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import api_request


SEVERITY_COLORS = {
    "Low": "#2e7d32",
    "Medium": "#f9a825",
    "High": "#ef6c00",
    "Critical": "#c62828",
    "Unavailable": "#607d8b",
}


def render_fleet_overview(token: str, sim_status: dict) -> None:
    st.header("Fleet Overview")
    st.caption("Prioritized active and historical shipments based on operational severity, violations, data reliability, and 30-min excursion risk.")

    run_id = sim_status.get("simulation_run_id") or "historical"
    shipments = api_request("GET", "/shipments", token=token, params={"simulation_run_id": run_id})
    alerts = api_request("GET", "/alerts", token=token)

    df = pd.DataFrame(shipments)
    al_df = pd.DataFrame(alerts)

    # Top KPI row
    active_cnt = int((df["shipment_status"] != "Delivered").sum()) if not df.empty else 0
    high_cnt = int((df["operational_severity"] == "High").sum()) if not df.empty else 0
    crit_cnt = int((df["operational_severity"] == "Critical").sum()) if not df.empty else 0
    open_alerts = int((al_df["current_status"] == "Open").sum()) if not al_df.empty else 0
    overdue_alerts = 0
    if not al_df.empty and sim_status.get("current_sim_ts_utc"):
        ref_ts = pd.Timestamp(sim_status["current_sim_ts_utc"])
        open_sub = al_df[al_df["current_status"] == "Open"]
        overdue_alerts = int((pd.to_datetime(open_sub["ack_deadline_ts_utc"]) < ref_ts).sum())
    elif not al_df.empty:
        overdue_alerts = int((al_df["escalation_level"] > 0).sum())
    gap_cnt = int(df["data_reliability"].isin(["unavailable", "degraded_single_source"]).sum()) if not df.empty else 0

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Active Shipments", active_cnt)
    k2.metric("High-Risk Shipments", high_cnt)
    k3.metric("Critical-Risk Shipments", crit_cnt)
    k4.metric("Open Alerts", open_alerts)
    k5.metric("Overdue / Escalated", overdue_alerts)
    k6.metric("Monitoring Gaps", gap_cnt)

    if df.empty:
        st.info("No shipment records found.")
        return

    # Filters
    f1, f2, f3, f4, f5 = st.columns(5)
    prod_sel = f1.multiselect("Product", sorted(df["product"].dropna().unique().tolist()))
    veh_sel = f2.multiselect("Vehicle", sorted(df["vehicle_id"].dropna().unique().tolist()))
    sev_sel = f3.multiselect("Risk Level", ["Critical", "High", "Medium", "Low"])
    stat_sel = f4.multiselect("Shipment Status", sorted(df["shipment_status"].dropna().unique().tolist()))
    rel_sel = f5.multiselect("Data Reliability", sorted(df["data_reliability"].dropna().unique().tolist()))

    filtered = df.copy()
    if prod_sel:
        filtered = filtered[filtered["product"].isin(prod_sel)]
    if veh_sel:
        filtered = filtered[filtered["vehicle_id"].isin(veh_sel)]
    if sev_sel:
        filtered = filtered[filtered["operational_severity"].isin(sev_sel)]
    if stat_sel:
        filtered = filtered[filtered["shipment_status"].isin(stat_sel)]
    if rel_sel:
        filtered = filtered[filtered["data_reliability"].isin(rel_sel)]

    filtered["Permissible Range (°C)"] = filtered.apply(
        lambda r: f"{r['min_permissible_temp']} to {r['max_permissible_temp']}", axis=1
    )
    filtered["Excursion Prob"] = filtered["excursion_probability"].apply(
        lambda v: f"{v * 100:.1f}%" if pd.notna(v) else "Unavailable"
    )
    filtered["Anomaly Info"] = filtered["detected_anomaly_types"].apply(
        lambda xs: ", ".join(xs) if isinstance(xs, list) and xs else "none"
    )

    display_cols = [
        "priority_rank",
        "shipment_id",
        "product",
        "vehicle_id",
        "current_temperature",
        "Permissible Range (°C)",
        "Excursion Prob",
        "operational_severity",
        "Anomaly Info",
        "data_reliability",
        "last_updated_utc",
    ]
    st.dataframe(filtered[display_cols], use_container_width=True, hide_index=True)

    # Quick shipment drill-down selector
    st.subheader("Inspect Shipment Details")
    c1, c2 = st.columns([3, 1])
    chosen = c1.selectbox(
        "Select a shipment to inspect telemetry, charts, and SHAP explanation",
        filtered["shipment_id"].tolist(),
        key="fleet_ship_select",
    )
    if c2.button("Open Shipment Details", use_container_width=True):
        st.session_state["selected_shipment_id"] = chosen
        st.session_state["nav_page"] = "Shipment Details"
        st.rerun()
