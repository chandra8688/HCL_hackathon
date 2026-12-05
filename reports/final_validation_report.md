# Final Validation Report (Phases 1–14)

## 1. Step 0 Corrections & Final Dataset Summary
- **Prediction Horizon Correction (Step 0.1)**: Anchored `target_excursion_30m` in `src/label_generation.py` to `(prediction_time_utc, prediction_time_utc + 30 min]` instead of `(ts_utc, ts_utc + 30 min]`. This altered the future horizon window on `475 / 2,016` delayed rows and produced `306` positive (`279` full + `27` partial-end), `1,570` negative, and `140` uncertain (`126` end-of-window + `14` sensor conflict) labels across `train` (`1,330` valid: `219` pos / `1,111` neg), `val` (`275` valid: `38` pos / `237` neg), and `test` (`271` valid: `49` pos / `222` neg).
- **Warning Lead Time Correction (Step 0.2)**: Evaluated `warning_lead_time = actual_excursion_ts - first_warning_pred_time` strictly using `prediction_time_utc`, separating valid `<= 30m` preventive warnings from `> 30m` extended early warnings.
- **Monitoring Gap vs. Delayed Reading Separation**: Separated `15–25 min` arrival delays (`data_reliability = delayed`) from true monitoring gaps (`> 25 min` or missing/NaN probe readings) in both batch evaluation and live arrival-time replay (`backend/simulation.py`).
- **Dependency Alignment**: Upgraded `streamlit==1.42.0` and `protobuf==4.25.8` alongside `numpy==2.2.6`, `pandas==2.2.2`, `scikit-learn==1.4.2`, `xgboost==3.4.1`, `lightgbm==4.7.0`, `catboost==1.2.10`, `shap==0.54.1`, `fastapi==0.140.13`, `plotly==5.22.0`; `python -m pip check` reports **zero broken requirements**.

## 2. Final Model Selection & Measured Evaluation Results
- **Selected Predictive Model**: `logreg_default` (`SimpleImputer(median) + StandardScaler + LogisticRegression`, `C=1.0`, `random_state=42`).
  - **Validation (`threshold = 0.40`)**: `Precision=1.0000`, `Recall=0.9737`, `F1=0.9867`, `PR-AUC=0.9987`, `Preventive PR-AUC=0.9798`, `Brier=0.0065`, `2/2` episodes predicted within `30m` (`mean=25.5 min`), `0` false alarms.
  - **Held-Out Test (`threshold = 0.40`)**: `Accuracy=0.9926`, `Precision=0.9796`, `Recall=0.9796`, `F1=0.9796`, `ROC-AUC=0.9962`, `PR-AUC=0.9676`, `Brier=0.0130`, `TN=221, FP=1, FN=1, TP=48`.
  - **Preventive-Only Held-Out Test (`is_currently_in_excursion == 0`)**: `Precision=1.0000`, `Recall=0.8750`, `F1=0.9333`, `PR-AUC=0.9861` (`TN=221, FP=0, FN=1, TP=7`).
  - **Incident-Level Held-Out Test**: `2/2` real excursion episodes (`SH1042`: `30.0 min` lead; `SH1045`: `26.0 min` lead; `mean=28.0 min`), `0` missed episodes, `1` false warning episode (`SH1044` single-tick spike).
- **Selected Anomaly Detection Model**: `IsolationForest` (`n_estimators=150, contamination=0.12, random_state=42`) + physical consistency rules:
  - **Validation**: ML-only `P=0.6538, R=0.5312, F1=0.5862, FPR=0.0398`; Combined `ML + Physical Rules` `P=0.6667, R=0.6875, F1=0.6769, FPR=0.0487` (`3/3` episodes, `0.0 min` delay).
  - **Held-Out Test**: ML-only `P=0.5172, R=0.6818, F1=0.5882, FPR=0.0651`; Combined `ML + Physical Rules` `P=0.5946, R=1.0000, F1=0.7458, FPR=0.0698` (`3/3` episodes, `0.0 min` delay).
  - **Synthetic Anomaly Tests**: `6/6` controlled scenarios passed separately from real data.

## 3. Database, Backend, Frontend & Simulation Verification
- **Database (`Data/cold_chain.db`, SQLite demonstration mode; PostgreSQL DDL in `database/schema_postgres.sql`)**: Idempotent import loaded `4` products, `16` equipment units, `48` shipments, `4,006` telemetry rows (`1,998` S1 + `2,008` S2), `87` historical S1 alerts, `257` alert history rows, `19` carrier incidents, and `97` reconciled incident links. Re-import inserted `0` duplicates.
- **Automated `pytest` Suite**: **18/18 tests passed** covering preprocessing, causal features, horizon labeling, leakage checks, prediction/guardrail, anomaly rules/synthetic tests, risk engine, alert engine (all 16 scenarios), DB persistence/restart recovery, FastAPI auth/RBAC/endpoints, and simulation replay/gap/reset.
- **Live Server & Streamlit Verification**: Verified live `uvicorn` (`http://127.0.0.1:8000/health` -> `200 OK`) and all 6 Streamlit pages (`Fleet Overview`, `Shipment Details`, `Alert Management`, `Equipment & Reconciliation`, `Operational Analytics`, `Model Performance`) via `streamlit.testing.v1.AppTest` with `0` exceptions. Note: live Chrome DevTools screenshot capture could not run because Chrome remote debugging was not enabled on the host.
