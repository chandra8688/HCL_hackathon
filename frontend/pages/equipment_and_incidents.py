"""Equipment Monitoring & Historical Incident Reconciliation page (Phases 12.6 & 12.7)."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from frontend.api_client import api_request


def render_equipment_and_incidents(token: str) -> None:
    st.header("Equipment Monitoring & Incident Reconciliation")
    tab1, tab2 = st.tabs(["Recurring Equipment Incidents", "Historical Incident Reconciliation (S1 vs S2)"])

    with tab1:
        win = st.selectbox("Time Window Filter", ["All History", "Last 7 Days", "Last 30 Days"])
        params = {}
        if win == "Last 7 Days":
            params["window_days"] = 7
        elif win == "Last 30 Days":
            params["window_days"] = 30

        eq_rows = api_request("GET", "/equipment", token=token, params=params)
        eq_df = pd.DataFrame(eq_rows)
        if eq_df.empty:
            st.info("No equipment incident history available.")
        else:
            st.dataframe(eq_df, use_container_width=True, hide_index=True)
            fig = px.bar(
                eq_df, x="equipment_id", y="distinct_incidents", color="maintenance_review_flag",
                title="Distinct Reconciled Incidents by Equipment (Flagged for Review when >= 3 relevant incidents)",
                color_discrete_map={True: "#c62828", False: "#1565c0"},
            )
            st.plotly_chart(fig, use_container_width=True)

            sel_eq = st.selectbox("Inspect Equipment Timeline", eq_df["equipment_id"].tolist())
            inc_rows = api_request("GET", f"/equipment/{sel_eq}/incidents", token=token)
            st.dataframe(pd.DataFrame(inc_rows), use_container_width=True, hide_index=True)

    with tab2:
        st.caption("Reconciled S1 internal alerts and S2 carrier incidents preserving source IDs and conflicting statuses.")
        rec_rows = api_request("GET", "/analytics/incident-reconciliation", token=token)
        rec_df = pd.DataFrame(rec_rows)
        if rec_df.empty:
            st.info("No reconciled incidents found.")
        else:
            status_filter = st.multiselect(
                "Reconciliation Status",
                sorted(rec_df["reconciliation_status"].unique().tolist()),
                default=sorted(rec_df["reconciliation_status"].unique().tolist()),
            )
            only_conflicts = st.checkbox("Show Status/Severity Conflicts Only", value=False)
            view = rec_df[rec_df["reconciliation_status"].isin(status_filter)]
            if only_conflicts:
                view = view[(view["status_conflict_flag"] == 1) | (view["severity_conflict_flag"] == 1)]
            st.dataframe(view, use_container_width=True, hide_index=True)
