"""Phase 14.2: End-to-end Database, API, Auth, Analytics, and Simulation Integration Tests."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from database.db import get_connection, init_db, query_all, query_one
from database.import_data import get_equipment_incident_summary, import_historical_data


def _setup_isolated_db(tmp_path: Path) -> Path:
    db_file = tmp_path / "test_cold_chain.db"
    init_db(db_file)
    import_historical_data(db_path=db_file)
    return db_file


def test_database_idempotency_fk_and_restart_persistence(tmp_path: Path) -> None:
    db_file = _setup_isolated_db(tmp_path)

    # Idempotent re-import inserts 0 duplicates
    second = import_historical_data(db_path=db_file)
    assert all(v == 0 for v in second.values())

    # Passwords stored hashed (never plaintext)
    u = query_one("SELECT username, password_hash FROM users WHERE username = 'supervisor1'", db_path=db_file)
    assert u is not None
    assert u["password_hash"].startswith("pbkdf2_sha256$")
    assert "supervisor123" not in u["password_hash"]

    # Foreign key constraint rejects invalid shipment_id
    conn = get_connection(db_file)
    try:
        with pytest.raises(sqlite3.IntegrityError):
            conn.execute(
                "INSERT INTO predictions (shipment_id, prediction_ts_utc, measurement_ts_utc, model_version, operational_severity, data_reliability) "
                "VALUES ('UNKNOWN_SH', '2026-11-25 10:00:00', '2026-11-25 10:00:00', 'v1', 'Low', 'reliable')"
            )
    finally:
        conn.close()

    # Equipment recurring incident rule
    eq = get_equipment_incident_summary(db_path=db_file)
    assert len(eq) == 16
    assert any(r["maintenance_review_flag"] for r in eq)


def test_api_auth_telemetry_lifecycle_and_restart_recovery(tmp_path: Path) -> None:
    db_file = _setup_isolated_db(tmp_path)

    app1 = create_app(db_path=db_file, enable_scheduler=False)
    with TestClient(app1) as c1:
        assert c1.get("/health").status_code == 200
        assert c1.get("/shipments/NOPE").status_code == 404

        # Invalid login rejected
        assert c1.post("/auth/login", json={"username": "operator1", "password": "wrong"}).status_code == 401

        op_tok = c1.post("/auth/login", json={"username": "operator1", "password": "operator123"}).json()["access_token"]
        sup_tok = c1.post("/auth/login", json={"username": "supervisor1", "password": "supervisor123"}).json()["access_token"]
        op_hdr = {"Authorization": f"Bearer {op_tok}"}
        sup_hdr = {"Authorization": f"Bearer {sup_tok}"}

        # Live telemetry ingestion exceeding Max_C triggers Actual Excursion alert
        ingest_res = c1.post(
            "/telemetry",
            headers=op_hdr,
            json={
                "shipment_id": "SH1001",
                "source": "S1",
                "sensor_id": "OPS-001",
                "measurement_ts_utc": "2026-11-20 12:00:00",
                "recorded_ts_utc": "2026-11-20 12:01:00",
                "temp_c": 9.5,
                "humidity_pct": 52.0,
                "ambient_c": 35.0,
                "compressor_util_pct": 85.0,
                "door_open": 0,
                "refrigeration_status": "Running",
                "speed_kmph": 40.0,
                "shipment_status": "In Transit",
                "simulation_run_id": "live",
            },
        )
        assert ingest_res.status_code == 200
        body = ingest_res.json()
        assert body["risk_assessment"]["actual_excursion"] is True
        assert len(body["alerts_affected"]) >= 1
        live_aid = body["alerts_affected"][0]
        assert live_aid.startswith("LIVE")

        # Duplicate telemetry reading does not create a second active alert
        ingest_res2 = c1.post(
            "/telemetry",
            headers=op_hdr,
            json={
                "shipment_id": "SH1001",
                "source": "S1",
                "sensor_id": "OPS-001",
                "measurement_ts_utc": "2026-11-20 12:10:00",
                "recorded_ts_utc": "2026-11-20 12:11:00",
                "temp_c": 9.8,
                "humidity_pct": 52.0,
                "ambient_c": 35.0,
                "compressor_util_pct": 88.0,
                "door_open": 0,
                "refrigeration_status": "Running",
                "speed_kmph": 40.0,
                "shipment_status": "In Transit",
                "simulation_run_id": "live",
            },
        )
        assert live_aid in ingest_res2.json()["alerts_affected"]
        exc_alerts = c1.get("/alerts", headers=op_hdr, params={"shipment_id": "SH1001", "alert_type": "Actual Excursion", "source": "live_generated"}).json()
        assert len(exc_alerts) == 1

        # Invalid transition Open -> Resolved rejected
        assert c1.post(f"/alerts/{live_aid}/resolve", headers=op_hdr, json={"notes": "skip"}).status_code == 400

        # Valid lifecycle + role enforcement
        assert c1.post(f"/alerts/{live_aid}/acknowledge", headers=op_hdr, json={"notes": "ack"}).status_code == 200
        assert c1.post(f"/alerts/{live_aid}/assign", headers=op_hdr, json={"assignee": "operator1"}).status_code == 403
        assert c1.post(f"/alerts/{live_aid}/assign", headers=sup_hdr, json={"assignee": "operator1"}).status_code == 200
        assert c1.post(f"/alerts/{live_aid}/investigate", headers=op_hdr, json={"notes": "checking"}).status_code == 200
        assert c1.post(f"/alerts/{live_aid}/corrective-action", headers=op_hdr, json={"corrective_action": "Restarted unit"}).status_code == 200
        assert c1.post(f"/alerts/{live_aid}/resolve", headers=op_hdr, json={"notes": "temp stabilized"}).status_code == 200
        assert c1.post(f"/alerts/{live_aid}/close", headers=op_hdr, json={"notes": "op close"}).status_code == 403
        assert c1.post(f"/alerts/{live_aid}/close", headers=sup_hdr, json={"notes": "sup close"}).status_code == 200

    # Simulate backend restart with a fresh FastAPI instance on same DB
    app2 = create_app(db_path=db_file, enable_scheduler=False)
    with TestClient(app2) as c2:
        alert_after = c2.get(f"/alerts/{live_aid}").json()
        assert alert_after["current_status"] == "Closed"
        hist_after = c2.get(f"/alerts/{live_aid}/history").json()
        assert len(hist_after) >= 7
        assert c2.get("/analytics/summary").json()["total_alerts"] >= 88
        assert len(c2.get("/analytics/alert-trends").json()) >= 1
        assert len(c2.get("/analytics/incident-reconciliation").json()) == 97


def test_simulation_replay_monitoring_gap_ooo_and_reset(tmp_path: Path) -> None:
    db_file = _setup_isolated_db(tmp_path)
    app = create_app(db_path=db_file, enable_scheduler=False)

    with TestClient(app) as client:
        sup_tok = client.post("/auth/login", json={"username": "supervisor1", "password": "supervisor123"}).json()["access_token"]
        hdr = {"Authorization": f"Bearer {sup_tok}"}

        # 1. Start SH1008 (S1 Monitoring Gap) and step through full replay
        st = client.post("/simulation/start", headers=hdr, json={"scenario": "SH1008 (S1 Monitoring Gap)", "playback_speed": 4.0})
        assert st.status_code == 200
        assert client.post("/simulation/pause", headers=hdr).json()["playback_state"] == "paused"
        assert client.post("/simulation/resume", headers=hdr).json()["playback_state"] == "running"

        step_res = client.post("/simulation/step", headers=hdr, json={"steps": 50}).json()
        assert step_res["processed_events_count"] == 50
        step_res2 = client.post("/simulation/step", headers=hdr, json={"steps": 50}).json()
        assert step_res2["processed_events_count"] > 50

        sim_alerts = client.get("/alerts", params={"source": "simulation_generated"}).json()
        assert any(a["alert_type"] == "Monitoring Gap" for a in sim_alerts)

        # Reset clears simulation alerts while preserving all 87 historical alerts
        client.post("/simulation/reset", headers=hdr)
        assert client.get("/alerts", params={"source": "simulation_generated"}).json() == []
        assert len(client.get("/alerts", params={"source": "historical_s1"}).json()) == 87

        # 2. Run SH1045 full replay and verify predictive + equipment/excursion alerts & escalation
        client.post("/simulation/start", headers=hdr, json={"scenario": "SH1045 (Predictive + Fault + S2 Missing)", "playback_speed": 4.0})
        client.post("/simulation/step", headers=hdr, json={"steps": 50})
        client.post("/simulation/step", headers=hdr, json={"steps": 50})
        sh45_alerts = client.get("/alerts", params={"shipment_id": "SH1045", "source": "simulation_generated"}).json()
        types_45 = {a["alert_type"] for a in sh45_alerts}
        assert "Excursion Prediction" in types_45
        assert "Equipment Risk" in types_45 or "Actual Excursion" in types_45
        assert any(a["escalation_level"] >= 1 for a in sh45_alerts)
