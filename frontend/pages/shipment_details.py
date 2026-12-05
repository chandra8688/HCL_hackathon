"""Shipment Details page with temperature, risk, refrigeration charts and SHAP panel (Phase 12.4)."""

from __future__ import annotations

import json
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from frontend.api_client import api_request


def render_shipment_details(token: str, sim_status: dict) -> None:
    st.header("Shipment Details & Explainable AI")
    run_id = sim_status.get("simulation_run_id") or "historical"
    ships = api_request("GET", "/shipments", token=token)
    ship_ids = [s["shipment_id"] for s in ships]
    default_sh = st.session_state.get("selected_shipment_id", ship_ids[0] if ship_ids else "SH1045")
    if default_sh not in ship_ids and ship_ids:
        default_sh = ship_ids[0]

    chosen = st.selectbox("Shipment ID", ship_ids, index=ship_ids.index(default_sh))
    st.session_state["selected_shipment_id"] = chosen

    sh_info = api_request("GET", f"/shipments/{chosen}", token=token)
    tel_rows = api_request("GET", f"/shipments/{chosen}/telemetry", token=token, params={"simulation_run_id": run_id})
    pred_rows = api_request("GET", f"/shipments/{chosen}/predictions", token=token, params={"simulation_run_id": run_id})
    risk_info = api_request("GET", f"/shipments/{chosen}/risk", token=token, params={"simulation_run_id": run_id})
    exp_info = api_request("GET", f"/shipments/{chosen}/explanation", token=token, params={"simulation_run_id": run_id})
    cfg = api_request("GET", "/config", token=token)
    alert_thresh_pct = float(cfg["prediction"]["default_probability_threshold"]) * 100.0

    tel_df = pd.DataFrame(tel_rows)
    pred_df = pd.DataFrame(pred_rows)

    cur_temp = None
    if not tel_df.empty:
        s1_t = tel_df[tel_df["source"] == "S1"].sort_values("measurement_ts_utc")
        if not s1_t.empty:
            cur_temp = s1_t["temp_c"].iloc[-1]

    # Header summary metrics
    m1, m2, m3, m4, m5, m6 = st.columns(6)
    m1.metric("Product", sh_info["product_name"])
    m2.metric("Vehicle / Equipment", f"{sh_info['vehicle_id']} / {sh_info['equipment_id']}")
    m3.metric("Limits (°C)", f"{sh_info['min_c']} to {sh_info['max_c']}")
    m4.metric("Current Temp", f"{cur_temp:.2f} °C" if cur_temp is not None else "N/A")
    rp = risk_info.get("risk_percentage")
    m5.metric("30-Min Risk %", f"{rp:.1f}%" if rp is not None else "Unavailable")
    m6.metric("Severity / Reliability", f"{risk_info.get('operational_severity', 'Low')} / {risk_info.get('data_reliability', 'N/A')}")

    # 1. Temperature Chart (S1 & S2 separately, preserving gaps & conflicts)
    if not tel_df.empty:
        s1_df = tel_df[tel_df["source"] == "S1"].sort_values("measurement_ts_utc")
        s2_df = tel_df[tel_df["source"] == "S2"].sort_values("measurement_ts_utc")

        fig_t = go.Figure()
        fig_t.add_trace(
            go.Scatter(
                x=s1_df["measurement_ts_utc"], y=s1_df["temp_c"],
                mode="lines+markers", name="S1 Internal Temp (°C)",
                line=dict(color="#1565c0", width=2), connectgaps=False,
            )
        )
        fig_t.add_trace(
            go.Scatter(
                x=s2_df["measurement_ts_utc"], y=s2_df["temp_c"],
                mode="lines+markers", name="S2 Carrier Temp (°C)",
                line=dict(color="#00897b", width=2, dash="dot"), connectgaps=False,
            )
        )
        fig_t.add_hline(y=sh_info["max_c"], line_dash="dash", line_color="#c62828", annotation_text=f"Max {sh_info['max_c']}°C")
        fig_t.add_hline(y=sh_info["min_c"], line_dash="dash", line_color="#c62828", annotation_text=f"Min {sh_info['min_c']}°C")
        exc_pts = s1_df[(s1_df["temp_c"] > sh_info["max_c"]) | (s1_df["temp_c"] < sh_info["min_c"])]
        if not exc_pts.empty:
            fig_t.add_trace(
                go.Scatter(
                    x=exc_pts["measurement_ts_utc"], y=exc_pts["temp_c"],
                    mode="markers", name="Out-of-Range Reading",
                    marker=dict(color="#c62828", size=10, symbol="diamond"),
                )
            )
        fig_t.update_layout(title="Temperature Telemetry (S1 vs S2)", xaxis_title="Measurement Time (UTC)", yaxis_title="Temperature (°C)", height=360)
        st.plotly_chart(fig_t, use_container_width=True)

    c_left, c_right = st.columns(2)

    # 2. Risk Percentage Chart (plotted on prediction_ts_utc!)
    with c_left:
        if not pred_df.empty:
            fig_r = go.Figure()
            fig_r.add_trace(
                go.Scatter(
                    x=pred_df["prediction_ts_utc"], y=pred_df["risk_percentage"],
                    mode="lines+markers", name="Predicted 30-Min Risk (%)",
                    line=dict(color="#ef6c00", width=2), connectgaps=False,
                )
            )
            fig_r.add_hline(
                y=alert_thresh_pct, line_dash="dash", line_color="#c62828",
                annotation_text=f"Alert Threshold ({alert_thresh_pct:.0f}%)",
            )
            fig_r.update_layout(
                title="Dynamic Excursion Risk Over Prediction Time",
                xaxis_title="Prediction Timestamp (UTC)", yaxis_title="Risk (%)",
                yaxis=dict(range=[0, 105]), height=320,
            )
            st.plotly_chart(fig_r, use_container_width=True)
        else:
            st.info("No prediction timeline stored yet for this run. Start a telemetry simulation or ingest readings.")

    # 3. Refrigeration & Ambient Chart
    with c_right:
        if not tel_df.empty:
            s1_df = tel_df[tel_df["source"] == "S1"].sort_values("measurement_ts_utc")
            fig_c = go.Figure()
            fig_c.add_trace(
                go.Scatter(
                    x=s1_df["measurement_ts_utc"], y=s1_df["compressor_util_pct"],
                    mode="lines+markers", name="Compressor Util (%)", line=dict(color="#6a1b9a", width=2),
                )
            )
            fig_c.add_trace(
                go.Scatter(
                    x=s1_df["measurement_ts_utc"], y=s1_df["ambient_c"],
                    mode="lines", name="Ambient Temp (°C)", line=dict(color="#607d8b", dash="dot"),
                )
            )
            fault_pts = s1_df[s1_df["refrigeration_status"] == "Fault"]
            if not fault_pts.empty:
                fig_c.add_trace(
                    go.Scatter(
                        x=fault_pts["measurement_ts_utc"], y=fault_pts["compressor_util_pct"],
                        mode="markers", name="Refrigeration Fault", marker=dict(color="#c62828", size=9, symbol="x"),
                    )
                )
            fig_c.update_layout(title="Refrigeration Load & Ambient Context", xaxis_title="Measurement Time (UTC)", yaxis_title="Value", height=320)
            st.plotly_chart(fig_c, use_container_width=True)

    # 4. Explainable AI Panel & Recommended Action
    st.subheader("Explainable AI (SHAP Feature Contributions) & Recommended Action")
    col_xai, col_rec = st.columns([2, 1])
    with col_xai:
        factors = exp_info.get("contributing_factors", [])
        if factors:
            for f in factors:
                st.write(f"- {f}")
        else:
            st.write("No live prediction explanation available yet.")
        st.caption(exp_info.get("note", "SHAP values explain model prediction contributions, not physical causality."))
    with col_rec:
        st.info(f"**Recommended Action:**\n\n{exp_info.get('recommended_action') or 'Continue routine cold-chain monitoring'}")
        st.caption("Authorized quality personnel remain responsible for pharmaceutical product disposition.")
