"""Operational Analytics page with database-backed KPIs, trends, and CSV export (Phase 12.8)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import api_request


def render_operational_analytics(token: str) -> None:
    st.header("Operational Analytics & Reporting")
    c1, c2, c3 = st.columns(3)
    scope = c1.selectbox("Data Scope", ["all", "historical", "simulation", "live"])
    start_dt = c2.text_input("Start Date (YYYY-MM-DD, optional)", value="")
    end_dt = c3.text_input("End Date (YYYY-MM-DD, optional)", value="")

    params = {"scope": scope}
    if start_dt.strip():
        params["start_date"] = start_dt.strip()
    if end_dt.strip():
        params["end_date"] = end_dt.strip()

    summary = api_request("GET", "/analytics/summary", token=token, params=params)
    trends = api_request("GET", "/analytics/alert-trends", token=token, params=params)
    resp_times = api_request("GET", "/analytics/response-times", token=token, params={"scope": scope})

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    k1.metric("Total Alerts (Distinct)", summary["total_alerts"])
    k2.metric("Critical Alerts", summary["critical_alerts"])
    k3.metric("Resolution Rate", f"{summary['resolution_rate_pct']:.1f}%")
    k4.metric("Escalation Rate", f"{summary['escalation_rate_pct']:.1f}%")
    ack_v = summary["avg_acknowledgment_time_min"]
    res_v = summary["avg_resolution_time_min"]
    k5.metric("Avg Ack Time", f"{ack_v:.1f} min" if ack_v is not None else "N/A")
    k6.metric("Avg Resolution Time", f"{res_v:.1f} min" if res_v is not None else "N/A")

    t_df = pd.DataFrame(trends)
    if not t_df.empty:
        fig_tr = go.Figure()
        fig_tr.add_trace(go.Bar(x=t_df["date"], y=t_df["generated"], name="Generated"))
        fig_tr.add_trace(go.Bar(x=t_df["date"], y=t_df["acknowledged"], name="Acknowledged"))
        fig_tr.add_trace(go.Bar(x=t_df["date"], y=t_df["resolved"], name="Resolved"))
        fig_tr.add_trace(go.Scatter(x=t_df["date"], y=t_df["critical_generated"], name="Critical", mode="lines+markers", line=dict(color="#c62828")))
        fig_tr.update_layout(barmode="group", title="Daily Alert Activity Trends", xaxis_title="Date", yaxis_title="Distinct Alerts")
        st.plotly_chart(fig_tr, use_container_width=True)
    else:
        st.info("No alert activity trends in the selected scope/date range.")

    col_a, col_b = st.columns(2)
    with col_a:
        sev_dist = summary.get("severity_distribution", {})
        if sev_dist:
            fig_s = px.pie(names=list(sev_dist.keys()), values=list(sev_dist.values()), title="Severity Distribution")
            st.plotly_chart(fig_s, use_container_width=True)
    with col_b:
        type_dist = summary.get("alert_type_distribution", {})
        if type_dist:
            fig_tp = px.bar(x=list(type_dist.keys()), y=list(type_dist.values()), title="Alert Type Distribution", labels={"x": "Alert Type", "y": "Count"})
            st.plotly_chart(fig_tp, use_container_width=True)

    rt_df = pd.DataFrame(resp_times)
    if not rt_df.empty:
        st.subheader("Per-Alert Response Metrics & CSV Export")
        st.dataframe(rt_df, use_container_width=True, hide_index=True)
        st.download_button(
            "Download Filtered Operational Report (CSV)",
            data=rt_df.to_csv(index=False).encode("utf-8"),
            file_name=f"cold_chain_analytics_{scope}.csv",
            mime="text/csv",
        )
