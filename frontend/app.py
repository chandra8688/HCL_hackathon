"""Phase 12: Pharmaceutical Cold Chain Control Center (Streamlit Frontend)."""

from __future__ import annotations

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from frontend.api_client import ApiError, api_request
from frontend.pages.alert_management import render_alert_management
from frontend.pages.equipment_and_incidents import render_equipment_and_incidents
from frontend.pages.fleet_overview import render_fleet_overview
from frontend.pages.model_performance import render_model_performance
from frontend.pages.operational_analytics import render_operational_analytics
from frontend.pages.shipment_details import render_shipment_details


st.set_page_config(
    page_title="Cold Chain Monitoring Control Center",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _render_login() -> None:
    st.title("Intelligent Cold Chain Logistics Control Center")
    st.subheader("Sign In")
    st.caption("Sign in with your assigned Operator, Supervisor, or Quality credentials.")

    with st.form("login_form"):
        username = st.text_input("Username", placeholder="Enter username")
        password = st.text_input("Password", type="password", placeholder="Enter password")
        submitted = st.form_submit_button("Login", use_container_width=True)

    if submitted:
        try:
            res = api_request("POST", "/auth/login", json_body={"username": username, "password": password})
            st.session_state["token"] = res["access_token"]
            st.session_state["user"] = {"username": res["username"], "role": res["role"]}
            st.rerun()
        except Exception as exc:
            st.error(f"Login failed: {exc}")


def _render_simulation_sidebar(token: str) -> dict:
    st.sidebar.divider()
    st.sidebar.subheader("IoT Telemetry Simulation")
    try:
        sim_status = api_request("GET", "/simulation/status", token=token)
    except Exception as exc:
        st.sidebar.error(f"Backend unreachable: {exc}")
        return {"playback_state": "offline"}

    scenarios = sim_status.get("available_scenarios", ["SH1045 (Predictive + Fault + S2 Missing)"])
    cur_scen = sim_status.get("scenario") or scenarios[0]
    scen_idx = scenarios.index(cur_scen) if cur_scen in scenarios else 0

    sel_scen = st.sidebar.selectbox("Scenario", scenarios, index=scen_idx)
    speed = st.sidebar.slider("Playback Speed (x)", min_value=0.5, max_value=10.0, value=float(sim_status.get("playback_speed", 2.0)), step=0.5)

    c1, c2 = st.sidebar.columns(2)
    if c1.button("Start", use_container_width=True):
        try:
            sim_status = api_request("POST", "/simulation/start", token=token, json_body={"scenario": sel_scen, "playback_speed": speed})
            st.rerun()
        except ApiError as err:
            st.sidebar.error(str(err))

    if c2.button("Reset", use_container_width=True):
        try:
            sim_status = api_request("POST", "/simulation/reset", token=token)
            st.rerun()
        except ApiError as err:
            st.sidebar.error(str(err))

    c3, c4 = st.sidebar.columns(2)
    if sim_status.get("playback_state") == "running":
        if c3.button("Pause", use_container_width=True):
            api_request("POST", "/simulation/pause", token=token)
            st.rerun()
    elif sim_status.get("playback_state") == "paused":
        if c3.button("Resume", use_container_width=True):
            api_request("POST", "/simulation/resume", token=token)
            st.rerun()
    else:
        c3.button("Pause", disabled=True, use_container_width=True)

    if c4.button("Step +1", use_container_width=True):
        try:
            api_request("POST", "/simulation/step", token=token, json_body={"steps": 1})
            st.rerun()
        except ApiError as err:
            st.sidebar.error(str(err))

    if st.sidebar.button("Step +10 Events", use_container_width=True):
        try:
            api_request("POST", "/simulation/step", token=token, json_body={"steps": 10})
            st.rerun()
        except ApiError as err:
            st.sidebar.error(str(err))

    st.sidebar.write(f"**State:** `{sim_status.get('playback_state')}`")
    st.sidebar.write(f"**Sim Time (UTC):** `{sim_status.get('current_sim_ts_utc') or 'N/A'}`")
    st.sidebar.write(f"**Processed:** `{sim_status.get('processed_events_count', 0)} / {sim_status.get('total_events_count', 0)}`")
    st.sidebar.write(f"**Run ID:** `{sim_status.get('simulation_run_id') or 'None'}`")
    return sim_status


def main() -> None:
    if "token" not in st.session_state or "user" not in st.session_state:
        _render_login()
        return

    token = st.session_state["token"]
    user = st.session_state["user"]

    st.sidebar.title("Cold Chain Monitor")
    st.sidebar.write(f"**User:** `{user['username']}` (`{user['role']}`)")
    if st.sidebar.button("Logout"):
        st.session_state.pop("token", None)
        st.session_state.pop("user", None)
        st.rerun()

    pages = [
        "Fleet Overview",
        "Shipment Details",
        "Alert Management",
        "Equipment & Reconciliation",
        "Operational Analytics",
        "Model Performance",
    ]
    cur_page = st.session_state.get("nav_page", "Fleet Overview")
    page = st.sidebar.radio("Navigation", pages, index=pages.index(cur_page) if cur_page in pages else 0)
    st.session_state["nav_page"] = page

    sim_status = _render_simulation_sidebar(token)
    if sim_status.get("playback_state") == "offline":
        return

    try:
        if page == "Fleet Overview":
            render_fleet_overview(token, sim_status)
        elif page == "Shipment Details":
            render_shipment_details(token, sim_status)
        elif page == "Alert Management":
            render_alert_management(token, user, sim_status)
        elif page == "Equipment & Reconciliation":
            render_equipment_and_incidents(token)
        elif page == "Operational Analytics":
            render_operational_analytics(token)
        elif page == "Model Performance":
            render_model_performance(token)
    except ApiError as err:
        st.error(str(err))
        if "401" in str(err):
            st.info("Session expired or backend restarted. Click **Logout** in the sidebar and sign in again.")

    if sim_status.get("playback_state") == "running":
        time.sleep(2.0)
        st.rerun()


if __name__ == "__main__":
    main()
