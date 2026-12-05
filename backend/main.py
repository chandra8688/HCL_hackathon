"""Phase 11: FastAPI Backend connecting ML Models, Risk Engine, Alert Engine, Simulation, and DB."""

from __future__ import annotations

import json
import os
import threading
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Dict, List, Optional

import joblib
import pandas as pd
from fastapi import Depends, FastAPI, HTTPException, Query, status
from fastapi.middleware.cors import CORSMiddleware

# Import prediction stack before shap/matplotlib
from src.prediction import load_predictive_model, load_predictive_splits
from src.anomaly_detection import load_anomaly_model
from src.config import load_config, resolve_path
from src.explainability import build_shap_explainer
from src.risk_engine import prioritize_shipments

from backend.analytics import (
    get_alert_trends,
    get_analytics_summary,
    get_incident_reconciliation_view,
    get_response_times,
)
from backend.auth import authenticate_user, create_access_token, get_current_user, require_roles
from backend.schemas import (
    AlertActionRequest,
    AssignAlertRequest,
    CorrectiveActionRequest,
    LoginRequest,
    LoginResponse,
    ResolveAlertRequest,
    SimulationStartRequest,
    SimulationStepRequest,
    TelemetryIngestRequest,
)
from backend.simulation import (
    SimulationController,
    apply_alert_lifecycle_action,
    ingest_telemetry_event,
    run_db_escalation_check,
)
from database.db import get_db_path, init_db, query_all, query_one
from database.import_data import get_equipment_incident_summary, import_historical_data


REQUIRED_MODEL_FILES = (
    "predictive_model.joblib",
    "anomaly_model.joblib",
    "preprocessing.joblib",
    "model_metadata.json",
)

REQUIRED_PROCESSED_FILES = (
    "integrated_telemetry.parquet",
    "s1_telemetry_clean.parquet",
    "s2_telemetry_clean.parquet",
    "shipment_mapping.csv",
    "s1_alert_lifecycle_summary.csv",
    "s1_alerts_processed.csv",
    "s2_incidents_processed.csv",
    "reconciled_incidents.csv",
    "model1_train.parquet",
    "model1_val.parquet",
    "model1_test.parquet",
)


def verify_deployment_artifacts(cfg: Dict[str, Any]) -> None:
    """Verify required models, metadata, and processed runtime files exist (case-exact paths)."""
    models_dir = resolve_path(cfg["paths"]["models_dir"], cfg)
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"], cfg)
    missing = [str(models_dir / f) for f in REQUIRED_MODEL_FILES if not (models_dir / f).exists()]
    missing.extend(str(proc_dir / f) for f in REQUIRED_PROCESSED_FILES if not (proc_dir / f).exists())
    if missing:
        raise RuntimeError(f"Required runtime artifacts missing on deployment machine: {missing}")


def load_runtime_state(db_path: str | Path | None = None) -> Dict[str, Any]:
    """Load config, DB, saved models, metadata, and SHAP explainer once per process."""
    cfg = load_config()
    verify_deployment_artifacts(cfg)
    models_dir = resolve_path(cfg["paths"]["models_dir"], cfg)

    resolved_db = init_db(db_path)
    if query_one("SELECT COUNT(*) AS cnt FROM shipments", db_path=resolved_db)["cnt"] == 0:
        import_historical_data(db_path=resolved_db)

    pred_bundle = load_predictive_model(cfg)
    anom_bundle = load_anomaly_model(cfg)
    preproc = joblib.load(models_dir / "preprocessing.joblib")
    metadata = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))

    # Background sample for SHAP (reads existing parquet without retraining)
    sp = load_predictive_splits(cfg)
    explainer = build_shap_explainer(pred_bundle["model"], sp["X_train"])

    runtime = {
        "cfg": cfg,
        "db_path": str(resolved_db),
        "pred_bundle": pred_bundle,
        "anom_bundle": anom_bundle,
        "preprocessing": preproc,
        "metadata": metadata,
        "explainer": explainer,
    }
    runtime["simulation"] = SimulationController(runtime, db_path=resolved_db)
    return runtime


def create_app(db_path: str | Path | None = None, enable_scheduler: bool = True) -> FastAPI:
    """Build FastAPI application with lifespan initialization and optional background scheduler."""
    state: Dict[str, Any] = {}
    stop_event = threading.Event()

    def _scheduler_loop() -> None:
        while not stop_event.is_set():
            try:
                rt = state.get("runtime")
                if rt is not None:
                    sim: SimulationController = rt["simulation"]
                    if sim.playback_state == "running":
                        sim.step(1)
                    now_utc = pd.Timestamp.utcnow().strftime("%Y-%m-%d %H:%M:%S")
                    run_db_escalation_check(now_utc, simulation_run_id=None, db_path=rt["db_path"])
                    sleep_sec = max(0.25, 1.5 / max(sim.playback_speed, 0.25))
                else:
                    sleep_sec = 1.0
            except Exception:
                sleep_sec = 1.5
            stop_event.wait(sleep_sec)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        state["runtime"] = load_runtime_state(db_path=db_path)
        bg_thread = None
        if enable_scheduler:
            bg_thread = threading.Thread(target=_scheduler_loop, daemon=True, name="coldchain-scheduler")
            bg_thread.start()
        yield
        stop_event.set()
        if bg_thread is not None:
            bg_thread.join(timeout=2.0)

    app = FastAPI(
        title="Intelligent Cold Chain Logistics Monitoring API",
        version="1.0.0",
        lifespan=lifespan,
    )
    allowed_origins_raw = os.environ.get("ALLOWED_ORIGINS", "*").strip()
    allowed_origins = [o.strip() for o in allowed_origins_raw.split(",") if o.strip()] or ["*"]
    app.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    def _rt() -> Dict[str, Any]:
        if "runtime" not in state:
            state["runtime"] = load_runtime_state(db_path=db_path)
        return state["runtime"]

    # ---------------- System Endpoints ----------------
    @app.get("/")
    def root() -> Dict[str, Any]:
        return {
            "service": "Intelligent Cold Chain Logistics Monitoring API",
            "status": "running",
            "docs": "/docs",
            "health": "/health",
        }

    @app.get("/health")
    def health() -> Dict[str, Any]:
        rt = _rt()
        return {
            "status": "ok",
            "db_path": rt["db_path"],
            "predictive_model": rt["pred_bundle"]["model_name"],
            "anomaly_model": rt["metadata"]["anomaly_model"]["selected_candidate"],
            "simulation_state": rt["simulation"].playback_state,
        }

    @app.get("/config")
    def get_config_endpoint() -> Dict[str, Any]:
        cfg = _rt()["cfg"]
        return {
            "time": cfg["time"],
            "prediction": cfg["prediction"],
            "anomaly_detection": cfg["anomaly_detection"],
            "risk_engine": cfg["risk_engine"],
            "alert_engine": cfg["alert_engine"],
        }

    @app.get("/model-info")
    def get_model_info() -> Dict[str, Any]:
        rt = _rt()
        reports_dir = resolve_path(rt["cfg"]["paths"]["reports_dir"], rt["cfg"])
        comp_csv = reports_dir / "model_comparison.csv"
        comp_records = pd.read_csv(comp_csv).to_dict(orient="records") if comp_csv.exists() else []
        return {
            "metadata": rt["metadata"],
            "model_comparison": comp_records,
            "pred_eval_md": (reports_dir / "prediction_evaluation.md").read_text(encoding="utf-8")
            if (reports_dir / "prediction_evaluation.md").exists()
            else "",
            "anom_eval_md": (reports_dir / "anomaly_evaluation.md").read_text(encoding="utf-8")
            if (reports_dir / "anomaly_evaluation.md").exists()
            else "",
        }

    # ---------------- Auth Endpoints ----------------
    @app.post("/auth/login", response_model=LoginResponse)
    def login(body: LoginRequest) -> LoginResponse:
        rt = _rt()
        user = authenticate_user(body.username, body.password, db_path=rt["db_path"])
        if user is None:
            raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail="Invalid username or password")
        token = create_access_token(user["username"], user["role"])
        return LoginResponse(access_token=token, username=user["username"], role=user["role"])

    @app.get("/auth/me")
    def auth_me(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        return user

    # ---------------- Shipment Endpoints ----------------
    @app.get("/shipments")
    def list_shipments(
        simulation_run_id: Optional[str] = None,
        product: Optional[str] = None,
        severity: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        rt = _rt()
        run_filter = simulation_run_id or rt["simulation"].run_id or "historical"
        ships = query_all(
            """
            SELECT s.*, p.product_name
            FROM shipments s
            JOIN products p ON s.product_id = p.product_id
            ORDER BY s.shipment_id
            """,
            db_path=rt["db_path"],
        )
        out: List[Dict[str, Any]] = []
        for s in ships:
            if product and s["product_name"] != product:
                continue
            latest_pred = query_one(
                """
                SELECT * FROM predictions
                WHERE shipment_id = ? AND simulation_run_id = ?
                ORDER BY prediction_ts_utc DESC, prediction_id DESC LIMIT 1
                """,
                (s["shipment_id"], run_filter),
                db_path=rt["db_path"],
            )
            if latest_pred is None and run_filter != "historical":
                latest_pred = query_one(
                    """
                    SELECT * FROM predictions
                    WHERE shipment_id = ?
                    ORDER BY prediction_ts_utc DESC, prediction_id DESC LIMIT 1
                    """,
                    (s["shipment_id"],),
                    db_path=rt["db_path"],
                )
            latest_tel = query_one(
                """
                SELECT temp_c, measurement_ts_utc, recorded_ts_utc, shipment_status
                FROM telemetry
                WHERE shipment_id = ? AND source = 'S1'
                  AND simulation_run_id IN (?, 'historical')
                ORDER BY CASE WHEN simulation_run_id = ? THEN 0 ELSE 1 END, measurement_ts_utc DESC
                LIMIT 1
                """,
                (s["shipment_id"], run_filter, run_filter),
                db_path=rt["db_path"],
            )
            anom_types = json.loads(latest_pred["anomaly_types_json"]) if latest_pred and latest_pred["anomaly_types_json"] else []
            sev = latest_pred["operational_severity"] if latest_pred else "Low"
            if severity and sev != severity:
                continue
            out.append(
                {
                    "shipment_id": s["shipment_id"],
                    "carrier_ref": s["carrier_ref"],
                    "product": s["product_name"],
                    "vehicle_id": s["vehicle_id"],
                    "equipment_id": s["equipment_id"],
                    "min_permissible_temp": s["min_c"],
                    "max_permissible_temp": s["max_c"],
                    "shipment_status": latest_tel["shipment_status"] if latest_tel else s["shipment_status"],
                    "current_temperature": latest_tel["temp_c"] if latest_tel else None,
                    "excursion_probability": latest_pred["excursion_probability"] if latest_pred else None,
                    "risk_percentage": latest_pred["risk_percentage"] if latest_pred else None,
                    "operational_severity": sev,
                    "anomaly_score": latest_pred["anomaly_score"] if latest_pred else None,
                    "detected_anomaly_types": anom_types,
                    "data_reliability": latest_pred["data_reliability"] if latest_pred else "historical_static",
                    "actual_excursion": bool(latest_pred["actual_excursion_flag"]) if latest_pred else False,
                    "excursion_sensor_conflict": bool(latest_pred["excursion_conflict_flag"]) if latest_pred else False,
                    "lower_temp_guardrail_flag": bool(latest_pred["lower_temp_guardrail_flag"]) if latest_pred else False,
                    "last_updated_utc": latest_pred["prediction_ts_utc"]
                    if latest_pred
                    else (latest_tel["recorded_ts_utc"] if latest_tel else s["start_time_utc"]),
                }
            )
        ranked_df = prioritize_shipments(out)
        return ranked_df.to_dict(orient="records") if not ranked_df.empty else []

    @app.get("/shipments/{shipment_id}")
    def get_shipment(shipment_id: str) -> Dict[str, Any]:
        rt = _rt()
        row = query_one(
            """
            SELECT s.*, p.product_name
            FROM shipments s JOIN products p ON s.product_id = p.product_id
            WHERE s.shipment_id = ?
            """,
            (shipment_id.upper(),),
            db_path=rt["db_path"],
        )
        if row is None:
            raise HTTPException(status_code=404, detail=f"Shipment '{shipment_id}' not found")
        return row

    @app.get("/shipments/{shipment_id}/telemetry")
    def get_shipment_telemetry(
        shipment_id: str,
        simulation_run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        rt = _rt()
        sh = shipment_id.upper()
        if query_one("SELECT shipment_id FROM shipments WHERE shipment_id = ?", (sh,), db_path=rt["db_path"]) is None:
            raise HTTPException(status_code=404, detail=f"Shipment '{shipment_id}' not found")
        run_id = simulation_run_id or rt["simulation"].run_id or "historical"
        rows = query_all(
            """
            SELECT * FROM telemetry
            WHERE shipment_id = ? AND simulation_run_id = ?
            ORDER BY measurement_ts_utc ASC, source ASC
            """,
            (sh, run_id),
            db_path=rt["db_path"],
        )
        if not rows and run_id != "historical":
            rows = query_all(
                "SELECT * FROM telemetry WHERE shipment_id = ? AND simulation_run_id = 'historical' ORDER BY measurement_ts_utc ASC, source ASC",
                (sh,),
                db_path=rt["db_path"],
            )
        return rows

    @app.get("/shipments/{shipment_id}/predictions")
    def get_shipment_predictions(
        shipment_id: str,
        simulation_run_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        rt = _rt()
        sh = shipment_id.upper()
        run_id = simulation_run_id or rt["simulation"].run_id
        if run_id:
            rows = query_all(
                "SELECT * FROM predictions WHERE shipment_id = ? AND simulation_run_id = ? ORDER BY prediction_ts_utc ASC",
                (sh, run_id),
                db_path=rt["db_path"],
            )
            if rows:
                return rows
        return query_all(
            "SELECT * FROM predictions WHERE shipment_id = ? ORDER BY prediction_ts_utc ASC",
            (sh,),
            db_path=rt["db_path"],
        )

    @app.get("/shipments/{shipment_id}/risk")
    def get_shipment_risk(shipment_id: str, simulation_run_id: Optional[str] = None) -> Dict[str, Any]:
        preds = get_shipment_predictions(shipment_id, simulation_run_id)
        if not preds:
            sh_info = get_shipment(shipment_id)
            return {
                "shipment_id": sh_info["shipment_id"],
                "operational_severity": "Low",
                "risk_percentage": None,
                "data_reliability": "no_live_prediction",
            }
        latest = preds[-1]
        latest["anomaly_types"] = json.loads(latest["anomaly_types_json"]) if latest.get("anomaly_types_json") else []
        latest["contributing_factors"] = (
            json.loads(latest["contributing_factors_json"]) if latest.get("contributing_factors_json") else []
        )
        return latest

    @app.get("/shipments/{shipment_id}/explanation")
    def get_shipment_explanation(shipment_id: str, simulation_run_id: Optional[str] = None) -> Dict[str, Any]:
        latest = get_shipment_risk(shipment_id, simulation_run_id)
        return {
            "shipment_id": shipment_id.upper(),
            "prediction_ts_utc": latest.get("prediction_ts_utc"),
            "risk_percentage": latest.get("risk_percentage"),
            "operational_severity": latest.get("operational_severity"),
            "contributing_factors": latest.get("contributing_factors", []),
            "recommended_action": latest.get("recommended_action", ""),
            "note": "SHAP explanations describe model prediction contributions using template text (no LLMs).",
        }

    # ---------------- Telemetry Ingestion Endpoint ----------------
    @app.post("/telemetry")
    def post_telemetry(
        body: TelemetryIngestRequest,
        user: Dict[str, Any] = Depends(get_current_user),
    ) -> Dict[str, Any]:
        rt = _rt()
        try:
            return ingest_telemetry_event(
                event=body.model_dump(),
                runtime=rt,
                source_mode="live",
                simulation_run_id=body.simulation_run_id,
                db_path=rt["db_path"],
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    # ---------------- Alert Endpoints ----------------
    @app.get("/alerts")
    def list_alerts(
        status_filter: Optional[str] = Query(default=None, alias="status"),
        severity: Optional[str] = None,
        alert_type: Optional[str] = None,
        shipment_id: Optional[str] = None,
        source: Optional[str] = None,
        assigned_operator: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        rt = _rt()
        where = ["1=1"]
        params: List[Any] = []
        if status_filter:
            where.append("current_status = ?")
            params.append(status_filter)
        if severity:
            where.append("severity = ?")
            params.append(severity)
        if alert_type:
            where.append("alert_type = ?")
            params.append(alert_type)
        if shipment_id:
            where.append("shipment_id = ?")
            params.append(shipment_id.upper())
        if source:
            where.append("source = ?")
            params.append(source)
        if assigned_operator:
            where.append("assigned_operator = ?")
            params.append(assigned_operator)
        return query_all(
            f"SELECT * FROM alerts WHERE {' AND '.join(where)} ORDER BY created_ts_utc DESC, alert_id DESC",
            params,
            db_path=rt["db_path"],
        )

    @app.get("/alerts/{alert_id}")
    def get_alert(alert_id: str) -> Dict[str, Any]:
        rt = _rt()
        row = query_one("SELECT * FROM alerts WHERE alert_id = ?", (alert_id,), db_path=rt["db_path"])
        if row is None:
            raise HTTPException(status_code=404, detail=f"Alert '{alert_id}' not found")
        return row

    @app.get("/alerts/{alert_id}/history")
    def get_alert_history(alert_id: str) -> List[Dict[str, Any]]:
        rt = _rt()
        get_alert(alert_id)
        return query_all(
            "SELECT * FROM alert_history WHERE alert_id = ? ORDER BY action_ts_utc ASC, action_id ASC",
            (alert_id,),
            db_path=rt["db_path"],
        )

    def _run_alert_action(
        alert_id: str,
        action: str,
        user: Dict[str, Any],
        notes: str = "",
        assignee: str | None = None,
        corrective_action: str = "",
        timestamp_utc: str | None = None,
    ) -> Dict[str, Any]:
        rt = _rt()
        try:
            return apply_alert_lifecycle_action(
                alert_id=alert_id,
                action=action,
                actor=user["username"],
                actor_role=user["role"],
                notes=notes,
                assignee=assignee,
                corrective_action=corrective_action,
                timestamp_utc=timestamp_utc,
                cfg=rt["cfg"],
                db_path=rt["db_path"],
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PermissionError as exc:
            raise HTTPException(status_code=403, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/alerts/{alert_id}/acknowledge")
    def ack_alert(
        alert_id: str,
        body: AlertActionRequest,
        user: Dict[str, Any] = Depends(require_roles("Operator", "Supervisor")),
    ) -> Dict[str, Any]:
        return _run_alert_action(alert_id, "acknowledge", user, notes=body.notes, timestamp_utc=body.timestamp_utc)

    @app.post("/alerts/{alert_id}/assign")
    def assign_alert_ep(
        alert_id: str,
        body: AssignAlertRequest,
        user: Dict[str, Any] = Depends(require_roles("Supervisor")),
    ) -> Dict[str, Any]:
        return _run_alert_action(
            alert_id, "assign", user, notes=body.notes, assignee=body.assignee, timestamp_utc=body.timestamp_utc
        )

    @app.post("/alerts/{alert_id}/investigate")
    def investigate_alert_ep(
        alert_id: str,
        body: AlertActionRequest,
        user: Dict[str, Any] = Depends(require_roles("Operator", "Supervisor")),
    ) -> Dict[str, Any]:
        return _run_alert_action(alert_id, "investigate", user, notes=body.notes, timestamp_utc=body.timestamp_utc)

    @app.post("/alerts/{alert_id}/notes")
    def add_alert_note(
        alert_id: str,
        body: AlertActionRequest,
        user: Dict[str, Any] = Depends(require_roles("Operator", "Supervisor", "Quality")),
    ) -> Dict[str, Any]:
        return _run_alert_action(alert_id, "note", user, notes=body.notes, timestamp_utc=body.timestamp_utc)

    @app.post("/alerts/{alert_id}/corrective-action")
    def add_corrective_action(
        alert_id: str,
        body: CorrectiveActionRequest,
        user: Dict[str, Any] = Depends(require_roles("Operator", "Supervisor")),
    ) -> Dict[str, Any]:
        return _run_alert_action(
            alert_id,
            "corrective_action",
            user,
            notes=body.notes,
            corrective_action=body.corrective_action,
            timestamp_utc=body.timestamp_utc,
        )

    @app.post("/alerts/{alert_id}/resolve")
    def resolve_alert_ep(
        alert_id: str,
        body: ResolveAlertRequest,
        user: Dict[str, Any] = Depends(require_roles("Operator", "Supervisor")),
    ) -> Dict[str, Any]:
        return _run_alert_action(
            alert_id,
            "resolve",
            user,
            notes=body.notes,
            corrective_action=body.corrective_action,
            timestamp_utc=body.timestamp_utc,
        )

    @app.post("/alerts/{alert_id}/close")
    def close_alert_ep(
        alert_id: str,
        body: AlertActionRequest,
        user: Dict[str, Any] = Depends(require_roles("Supervisor")),
    ) -> Dict[str, Any]:
        return _run_alert_action(alert_id, "close", user, notes=body.notes, timestamp_utc=body.timestamp_utc)

    # ---------------- Equipment Endpoints ----------------
    @app.get("/equipment")
    def list_equipment(window_days: Optional[int] = None) -> List[Dict[str, Any]]:
        rt = _rt()
        return get_equipment_incident_summary(window_days=window_days, db_path=rt["db_path"])

    @app.get("/equipment/{equipment_id}")
    def get_equipment(equipment_id: str) -> Dict[str, Any]:
        rt = _rt()
        eq_id = equipment_id.upper()
        eq = query_one("SELECT * FROM equipment WHERE equipment_id = ?", (eq_id,), db_path=rt["db_path"])
        if eq is None:
            raise HTTPException(status_code=404, detail=f"Equipment '{equipment_id}' not found")
        summary = [r for r in get_equipment_incident_summary(db_path=rt["db_path"]) if r["equipment_id"] == eq_id]
        return {**eq, "summary": summary[0] if summary else {}}

    @app.get("/equipment/{equipment_id}/incidents")
    def get_equipment_incidents(equipment_id: str) -> List[Dict[str, Any]]:
        rt = _rt()
        eq_id = equipment_id.upper()
        if query_one("SELECT equipment_id FROM equipment WHERE equipment_id = ?", (eq_id,), db_path=rt["db_path"]) is None:
            raise HTTPException(status_code=404, detail=f"Equipment '{equipment_id}' not found")
        return query_all(
            """
            SELECT l.*, a.alert_type AS s1_alert_type, a.current_status AS s1_status, a.created_ts_utc AS s1_created_utc,
                   c.event_type AS s2_event_type, c.carrier_alert_status AS s2_status, c.event_ts_utc AS s2_event_utc
            FROM incident_links l
            LEFT JOIN alerts a ON l.s1_alert_id = a.alert_id
            LEFT JOIN historical_carrier_incidents c ON l.s2_carrier_alert_id = c.carrier_alert_id
            WHERE l.equipment_id = ?
            ORDER BY COALESCE(c.event_ts_utc, a.created_ts_utc) DESC
            """,
            (eq_id,),
            db_path=rt["db_path"],
        )

    # ---------------- Analytics Endpoints ----------------
    @app.get("/analytics/summary")
    def analytics_summary(
        scope: str = "all", start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> Dict[str, Any]:
        return get_analytics_summary(scope=scope, start_date=start_date, end_date=end_date, db_path=_rt()["db_path"])

    @app.get("/analytics/alert-trends")
    def analytics_trends(
        scope: str = "all", start_date: Optional[str] = None, end_date: Optional[str] = None
    ) -> List[Dict[str, Any]]:
        return get_alert_trends(scope=scope, start_date=start_date, end_date=end_date, db_path=_rt()["db_path"])

    @app.get("/analytics/response-times")
    def analytics_response_times(scope: str = "all") -> List[Dict[str, Any]]:
        return get_response_times(scope=scope, db_path=_rt()["db_path"])

    @app.get("/analytics/equipment-incidents")
    def analytics_equipment_incidents(window_days: Optional[int] = None) -> List[Dict[str, Any]]:
        return get_equipment_incident_summary(window_days=window_days, db_path=_rt()["db_path"])

    @app.get("/analytics/incident-reconciliation")
    def analytics_reconciliation() -> List[Dict[str, Any]]:
        return get_incident_reconciliation_view(db_path=_rt()["db_path"])

    # ---------------- Simulation Endpoints ----------------
    @app.post("/simulation/start")
    def sim_start(
        body: SimulationStartRequest,
        user: Dict[str, Any] = Depends(get_current_user),
    ) -> Dict[str, Any]:
        try:
            return _rt()["simulation"].start(body.scenario, body.playback_speed)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/simulation/pause")
    def sim_pause(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        return _rt()["simulation"].pause()

    @app.post("/simulation/resume")
    def sim_resume(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        return _rt()["simulation"].resume()

    @app.post("/simulation/step")
    def sim_step(
        body: SimulationStepRequest,
        user: Dict[str, Any] = Depends(get_current_user),
    ) -> Dict[str, Any]:
        try:
            return _rt()["simulation"].step(body.steps)
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/simulation/reset")
    def sim_reset(user: Dict[str, Any] = Depends(get_current_user)) -> Dict[str, Any]:
        return _rt()["simulation"].reset()

    @app.get("/simulation/status")
    def sim_status() -> Dict[str, Any]:
        return _rt()["simulation"].status()

    return app


app = create_app()


if __name__ == "__main__":
    import uvicorn

    port = int(os.environ.get("PORT", 8000))
    uvicorn.run("backend.main:app", host="0.0.0.0", port=port)
