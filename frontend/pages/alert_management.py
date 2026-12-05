"""Centralized Alert Management & Lifecycle page (Phase 12.5)."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from frontend.api_client import ApiError, api_request


def render_alert_management(token: str, user: dict, sim_status: dict) -> None:
    st.header("Centralized Alert Management")
    st.caption("Search, filter, acknowledge, assign, investigate, resolve, and close active and historical alerts with full audit trail.")

    alerts = api_request("GET", "/alerts", token=token)
    df = pd.DataFrame(alerts)
    if df.empty:
        st.info("No alerts available.")
        return

    # Filters
    c1, c2, c3, c4, c5 = st.columns(5)
    f_type = c1.multiselect("Alert Type", sorted(df["alert_type"].dropna().unique().tolist()))
    f_sev = c2.multiselect("Severity", ["Critical", "High", "Medium", "Low"])
    f_stat = c3.multiselect("Status", ["Open", "Acknowledged", "Investigating", "Resolved", "Closed"])
    f_src = c4.multiselect("Source", sorted(df["source"].dropna().unique().tolist()))
    f_ship = c5.text_input("Shipment Filter", value="")

    filt = df.copy()
    if f_type:
        filt = filt[filt["alert_type"].isin(f_type)]
    if f_sev:
        filt = filt[filt["severity"].isin(f_sev)]
    if f_stat:
        filt = filt[filt["current_status"].isin(f_stat)]
    if f_src:
        filt = filt[filt["source"].isin(f_src)]
    if f_ship.strip():
        filt = filt[filt["shipment_id"].str.contains(f_ship.strip().upper(), na=False)]

    ref_ts = pd.Timestamp(sim_status["current_sim_ts_utc"]) if sim_status.get("current_sim_ts_utc") else pd.Timestamp.utcnow().tz_localize(None)

    def _sla_text(row: pd.Series) -> str:
        if row["current_status"] != "Open":
            return row["escalation_status"]
        dl = pd.Timestamp(row["ack_deadline_ts_utc"])
        diff_min = (dl - ref_ts).total_seconds() / 60.0
        if diff_min >= 0:
            return f"{diff_min:.0f}m remaining"
        return f"OVERDUE by {-diff_min:.0f}m ({row['escalation_status']})"

    filt["SLA / Escalation"] = filt.apply(_sla_text, axis=1)
    show_cols = [
        "alert_id", "shipment_id", "equipment_id", "alert_type", "severity",
        "predicted_risk_pct", "created_ts_utc", "assigned_operator",
        "current_status", "source", "SLA / Escalation",
    ]
    st.dataframe(filt[show_cols], use_container_width=True, hide_index=True)

    if filt.empty:
        return

    st.divider()
    sel_id = st.selectbox("Select Alert ID for Actions & Audit History", filt["alert_id"].tolist())
    sel_alert = api_request("GET", f"/alerts/{sel_id}", token=token)
    hist_rows = api_request("GET", f"/alerts/{sel_id}/history", token=token)

    d1, d2 = st.columns([1.2, 1])
    with d1:
        st.subheader(f"Alert {sel_id} Details")
        st.write(
            f"**Shipment:** `{sel_alert['shipment_id']}` | **Equipment:** `{sel_alert['equipment_id']}` | "
            f"**Type:** `{sel_alert['alert_type']}` | **Severity:** `{sel_alert['severity']}` | "
            f"**Status:** `{sel_alert['current_status']}` | **Source:** `{sel_alert['source']}`"
        )
        st.write(f"**Explanation:** {sel_alert.get('explanation')}")
        st.write(f"**Recommended Action:** {sel_alert.get('recommended_action')}")

        # Functional backend-persisted lifecycle action forms
        st.subheader("Lifecycle Actions")
        notes_in = st.text_input("Operator / Supervisor Notes", key="alert_notes_in")
        act_ts = sim_status.get("current_sim_ts_utc")

        b1, b2, b3, b4, b5 = st.columns(5)
        if b1.button("Acknowledge"):
            try:
                api_request("POST", f"/alerts/{sel_id}/acknowledge", token=token, json_body={"notes": notes_in, "timestamp_utc": act_ts})
                st.success("Alert acknowledged.")
                st.rerun()
            except ApiError as err:
                st.error(str(err))

        if b2.button("Investigate"):
            try:
                api_request("POST", f"/alerts/{sel_id}/investigate", token=token, json_body={"notes": notes_in, "timestamp_utc": act_ts})
                st.success("Investigation started.")
                st.rerun()
            except ApiError as err:
                st.error(str(err))

        if b3.button("Add Note"):
            try:
                api_request("POST", f"/alerts/{sel_id}/notes", token=token, json_body={"notes": notes_in, "timestamp_utc": act_ts})
                st.success("Note recorded.")
                st.rerun()
            except ApiError as err:
                st.error(str(err))

        if b4.button("Resolve"):
            try:
                api_request("POST", f"/alerts/{sel_id}/resolve", token=token, json_body={"notes": notes_in, "timestamp_utc": act_ts})
                st.success("Alert resolved.")
                st.rerun()
            except ApiError as err:
                st.error(str(err))

        if b5.button("Close (Supervisor)"):
            try:
                api_request("POST", f"/alerts/{sel_id}/close", token=token, json_body={"notes": notes_in, "timestamp_utc": act_ts})
                st.success("Alert closed.")
                st.rerun()
            except ApiError as err:
                st.error(str(err))

        c_asg, c_corr = st.columns(2)
        with c_asg:
            assignee_in = st.text_input("Assign Operator", value="operator1")
            if st.button("Assign Alert (Supervisor)"):
                try:
                    api_request("POST", f"/alerts/{sel_id}/assign", token=token, json_body={"assignee": assignee_in, "notes": notes_in, "timestamp_utc": act_ts})
                    st.success(f"Assigned to {assignee_in}.")
                    st.rerun()
                except ApiError as err:
                    st.error(str(err))
        with c_corr:
            corr_in = st.text_input("Corrective Action Taken", value="Inspected refrigeration unit")
            if st.button("Record Corrective Action"):
                try:
                    api_request("POST", f"/alerts/{sel_id}/corrective-action", token=token, json_body={"corrective_action": corr_in, "notes": notes_in, "timestamp_utc": act_ts})
                    st.success("Corrective action recorded.")
                    st.rerun()
                except ApiError as err:
                    st.error(str(err))

    with d2:
        st.subheader("Append-Only Audit Timeline")
        if hist_rows:
            st.dataframe(
                pd.DataFrame(hist_rows)[["action_ts_utc", "action_type", "previous_status", "new_status", "performed_by", "investigation_notes", "corrective_action"]],
                use_container_width=True,
                hide_index=True,
            )
        else:
            st.info("No audit entries recorded.")
