# Intelligent Cold Chain Logistics Monitoring & Predictive Alert Management System

End-to-end pharmaceutical cold-chain monitoring, 30-minute temperature excursion prediction, anomaly detection, SHAP explainability, risk prioritization, alert lifecycle management, and live telemetry simulation for the HCLTech Campus Hiring Hackathon.

> **Disclaimer**: No LLMs or Generative AI are used inside the application. Authorized quality personnel remain responsible for final pharmaceutical product disposition.

## 1. Problem Statement & Objective
Pharmaceutical shipments (vaccines, insulin, medicines, biological materials) require strict product-specific temperature ranges (`2°C–8°C`, `-20°C–-15°C`, `15°C–25°C`, plus shipment-level overrides). Conventional threshold alerts only fire after an excursion has already happened, while sensor faults, missing readings, delayed arrivals, and fragmented alert logs hide root causes. This system solves all **13 hackathon business problems** by predicting excursions within 30 minutes of prediction time, detecting sensor/equipment anomalies, prioritizing fleet risk, tracking alerts from creation through closure with SLA escalation, and providing database-backed operational analytics.

## 2. Final Architecture

- **Pipeline A (ML & Live Monitoring)**:
  `S1 Logistics Telemetry + S2 Carrier Telemetry` → `Preprocessing & Clock/ID Alignment` → `Causal Feature Engineering (48 predictive, 23 anomaly)` → `LogisticRegression (30-min Excursion Probability) + IsolationForest & Physical Rules` → `Rule-Based Risk Assessment Engine` → `Alert Management Engine` → `SQLite / PostgreSQL Schema + FastAPI Backend` → `Streamlit + Plotly Control Center`
- **Pipeline B (Historical Incidents)**:
  `S1 Alert Activity + S2 Carrier Incidents` → `Incident Processing & Reconciliation` → `SQLite / PostgreSQL` → `Equipment Monitoring & Operational Analytics`

## 3. Dataset & Feature Engineering Overview
- **Raw Workbook**: `Data/raw/Cold_Chain_All_13_Scenarios_Dataset.xlsx` (`48` shipments, `16` vehicles/equipment units, `4` products; organizer sheet excluded).
- **Cleaned & Integrated Telemetry**: `2,016` uniform 10-min slots across `48` shipments (`Data/processed/integrated_telemetry.parquet`), preserving separate S1 & S2 temperatures, `NaN` probe dropouts, `28.5°C` spikes, `-2°C` calibration drifts, and `+10 min` S2 clock offsets (`SH1013, SH1026, SH1039`).
- **Causal Features & Leakage Prevention**: Rolling windows, lags, 10/20/30-min trends, S1–S2 disagreements, and delays respect both measurement time (`ts_utc`) and arrival time (`rec_utc <= prediction_time_utc`). Targets (`target_excursion_30m`) are anchored to `(prediction_time_utc, prediction_time_utc + 30 min]`.
- **Chronological Shipment Split (70:15:15)**: `34` train (`1,330` valid labels: `219` pos / `1,111` neg), `7` val (`275` valid: `38` pos / `237` neg), `7` test (`271` valid: `49` pos / `222` neg).

## 4. Models, Selection Justification & Evaluation Results
- **Selected Predictive Model**: `LogisticRegression` (`logreg_default`, median imputation + `StandardScaler`), selected on validation (`PR-AUC = 0.9987`, `Preventive PR-AUC = 0.9798`, `Brier = 0.0065`) over `CatBoost`, `XGBoost`, `LightGBM`, and the `TemperatureTrendBaseline` (`Preventive PR-AUC = 0.8409`).
- **Operational Threshold**: **`40%`** (`0.40`), achieving `1.0000` precision and `0.9737` recall on validation (`0` false alarms) and `0.9796` F1 (`99.26%` accuracy, `TN=221, FP=1, FN=1, TP=48`) on held-out test (`0.9333` preventive-only F1, `2/2` excursion episodes predicted within the 30-min horizon at `26.0` and `30.0` min lead time).
- **Risk Percentage & Bands**: `risk_percentage = positive_class_probability * 100`. Bands: `Low (<30%)`, `Medium (30–<70%)`, `High (70–<85%)`, `Critical (>=85%)`.
- **Lower-Temperature Guardrail**: Because historical data contains `0` lower-bound excursions, `check_lower_temperature_guardrail()` uses physical rate projection (`temp + rate * 30 < Min_C`) separately from ML probability.
- **Selected Anomaly Detection**: `IsolationForest` (`n_estimators=150, contamination=0.12, random_state=42`) + physical consistency rules (`sensor_anomaly`, `equipment_risk`, `cooling_instability`, `monitoring_gap` > 25 min), achieving `100%` recall (`0.7458` F1, `6.98%` FPR) on held-out test verified anomalies and `6/6` on controlled synthetic scenarios.

## 5. Database, API & Frontend
- **Database (`database/schema.sql`, `database/schema_postgres.sql`, `database/db.py`)**: 11 relational tables (`products`, `equipment`, `shipments`, `simulation_runs`, `telemetry`, `predictions`, `alerts`, `alert_history`, `historical_carrier_incidents`, `incident_links`, `users`). Uses SQLite demonstration mode (`Data/cold_chain.db`) by default when PostgreSQL is not installed locally; PostgreSQL DDL is provided in `database/schema_postgres.sql`.
- **FastAPI Backend (`backend/main.py`)**: System (`/health`, `/config`, `/model-info`), Auth (`/auth/login`, `/auth/me`), Shipments (`/shipments`, `/shipments/{id}/telemetry|predictions|risk|explanation`), Ingestion (`POST /telemetry`), Alerts (`/alerts`, `/alerts/{id}/history|acknowledge|assign|investigate|notes|corrective-action|resolve|close`), Equipment (`/equipment`, `/equipment/{id}/incidents`), Analytics (`/analytics/summary|alert-trends|response-times|equipment-incidents|incident-reconciliation`), and Simulation (`/simulation/start|pause|resume|step|reset|status`).
- **Streamlit Frontend (`frontend/app.py`)**: Login/Logout, persistent sidebar Simulation Controls, and 6 pages (`Fleet Overview`, `Shipment Details`, `Alert Management`, `Equipment & Reconciliation`, `Operational Analytics`, `Model Performance`).

## 6. Installation & Startup (Windows)

```powershell
# 1. Install tested dependencies
python -m pip install -r requirements.txt

# 2. (Optional) Regenerate Phases 1-6 artifacts
python run_pipeline.py
python -m src.model_evaluation

# 3. Initialize DB and import historical datasets (idempotent)
python -m database.import_data

# 4. Run full automated test suite
python -m pytest -v

# 5. Start FastAPI backend + Streamlit dashboard
.\start_app.ps1
```
Or start manually in two terminals:
```powershell
python -m uvicorn backend.main:app --host 127.0.0.1 --port 8000
python -m streamlit run frontend/app.py --server.port 8501
```
Open `http://127.0.0.1:8501`. Configure account passwords in `.env` (`DEMO_SUPERVISOR_PASSWORD`, `DEMO_OPERATOR_PASSWORD`, `DEMO_QUALITY_PASSWORD`) before starting; in local development mode only, local fallback test accounts exist if env vars are unset, whereas cloud production (`COLDCHAIN_ENV=production`) requires explicit env var passwords.

## 7. Cloud Deployment (Render + Streamlit Community Cloud)
- **Python Version**: Pinned to **`3.12.10`** via `.python-version`, `runtime.txt`, and `render.yaml` (`PYTHON_VERSION=3.12.10`), preserving `scikit-learn==1.4.2` compatibility without Python 3.14 wheel build failures.
- **Split Dependencies**:
  - Backend (Render): `requirements-backend.txt` (runtime inference uses saved `LogisticRegression` + `IsolationForest` + `SHAP`; training-only packages `xgboost`, `lightgbm`, `catboost` live in `requirements-training.txt`)
  - Frontend (Streamlit Community Cloud): `frontend/requirements.txt` (also `requirements-frontend.txt`)
  - Full local dev + training + notebooks + tests: `requirements.txt`
- **Backend Config (`hcl-hackathon-backend`)**: `render.yaml`, `railway.toml`, `Procfile` (`python -m uvicorn backend.main:app --host 0.0.0.0 --port $PORT`, health check `/health`).
- **Frontend Config**: Deploy `frontend/app.py` with **Python 3.12** selected in Streamlit Cloud Advanced Settings and set `API_BASE_URL` in Streamlit Secrets (template in `.streamlit/secrets.toml.example`).
- **Storage Note**: SQLite (`COLDCHAIN_DB_PATH`) auto-initializes historical data on boot without overwriting existing data; however, SQLite on a free Render instance is ephemeral across restarts/redeploys unless a persistent disk is attached or `database/db.py` is migrated to PostgreSQL using `database/schema_postgres.sql`.

## 8. Demonstration Guide (5–8 Minutes)
1. Explain the cold-chain problem & dual-source architecture (`S1 Logistics` + `S2 Carrier`).
2. Log into Streamlit as `supervisor1` and inspect **Fleet Overview** KPIs & ranked shipments.
3. In the sidebar, select **`SH1045 (Predictive + Fault + S2 Missing)`**, click **Start**, and step through events to watch arrival-time replay (`rec_utc` order) raise risk `%` before the actual breach.
4. Open **Shipment Details** for `SH1045` to view S1 vs. S2 temperatures, dynamic risk curve (`40%` threshold), compressor fault markers, and SHAP explanation factors.
5. Open **Alert Management**, inspect `Excursion Prediction` / `Equipment Risk` / `Monitoring Gap` alerts, demonstrate overdue SLA escalation, acknowledge, assign to `operator1`, investigate, log corrective action, resolve, and close with Supervisor authorization, inspecting the append-only audit timeline.
6. Open **Equipment & Reconciliation** (`RF211` / `RF202` recurring flags + S1/S2 discrepancies), **Operational Analytics** (trends, response times, CSV export), and **Model Performance**.

## 9. Known Limitations
- Historical dataset contains `0` lower-temperature excursions; lower-bound warnings rely on the physical trend guardrail.
- Only `7` shipments each in validation and test limits statistical power; near-perfect metrics reflect this benchmark dataset.
- Local prototype uses SQLite (`Data/cold_chain.db`) when PostgreSQL is unavailable; `database/schema_postgres.sql` provides the PostgreSQL schema.
- Only `7/87` historical S1 alerts overlap telemetry windows (`80` are synthetic multi-day operational histories).
