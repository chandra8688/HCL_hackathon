"""Phase 7: Rule-Based Risk Assessment Engine, Dynamic Reassessment, and Prioritization."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np
import pandas as pd

from src.anomaly_detection import detect_anomalies
from src.config import load_config
from src.explainability import explain_prediction
from src.prediction import predict_excursion


SEVERITY_ORDER: Dict[str, int] = {"Low": 1, "Medium": 2, "High": 3, "Critical": 4}


def _max_severity(sev_a: str, sev_b: str) -> str:
    return sev_a if SEVERITY_ORDER.get(sev_a, 0) >= SEVERITY_ORDER.get(sev_b, 0) else sev_b


def classify_base_risk_band(risk_percentage: float | None, cfg: Dict[str, Any] | None = None) -> str:
    """Classify risk percentage into Low / Medium / High / Critical bands."""
    if risk_percentage is None or np.isnan(risk_percentage):
        return "Medium"
    cfg = cfg or load_config()
    bands = cfg["risk_engine"]["bands"]
    if risk_percentage < float(bands["low_max"]):
        return "Low"
    if risk_percentage < float(bands["medium_max"]):
        return "Medium"
    if risk_percentage < float(bands["high_max"]):
        return "High"
    return "Critical"


def _select_recommended_action(
    actual_excursion: bool,
    excursion_conflict: bool,
    lower_guardrail: bool,
    anomaly_types: List[str],
    reliability: str,
    severity: str,
    door_open: Any,
) -> str:
    """Select predefined operational recommendations (never makes pharmaceutical product disposition decisions)."""
    actions: List[str] = []
    if actual_excursion or excursion_conflict:
        actions.append("Request authorized quality personnel to review a possible excursion")
    if "monitoring_gap" in anomaly_types or reliability in ("unavailable", "degraded_single_source"):
        actions.append("Restore sensor connectivity and verify telemetry stream")
    if "sensor_anomaly" in anomaly_types or excursion_conflict:
        actions.append("Inspect conflicting sensor readings")
    if "equipment_risk" in anomaly_types or "cooling_instability" in anomaly_types:
        actions.append("Inspect refrigeration equipment")
    if pd.notna(door_open) and float(door_open) == 1.0:
        actions.append("Verify compartment doors")
    if lower_guardrail:
        actions.append("Check refrigeration setpoint to prevent under-cooling excursion")
    if not actions:
        if severity in ("High", "Critical"):
            actions.append("Monitor compartment closely and prepare preventive cooling intervention")
        else:
            actions.append("Continue routine cold-chain monitoring")
    # Deduplicate preserving order
    return "; ".join(dict.fromkeys(actions))


def assess_shipment_risk(
    observation: Dict[str, Any] | pd.Series | pd.DataFrame,
    pred_bundle: Dict[str, Any],
    anomaly_bundle: Dict[str, Any],
    explainer: Any | None = None,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Assess current shipment operational risk by combining Model 1, Model 2, limits, and reliability."""
    cfg = cfg or load_config()
    if isinstance(observation, pd.DataFrame):
        if len(observation) != 1:
            raise ValueError("assess_shipment_risk expects a single observation row.")
        obs = observation.iloc[0]
    elif isinstance(observation, pd.Series):
        obs = observation
    else:
        obs = pd.Series(observation)

    anom_out = detect_anomalies(obs, anomaly_bundle, cfg)
    reliability = anom_out["data_reliability_status"]
    anomaly_types = anom_out["detected_anomaly_types"]

    s1_t = obs.get("s1_temp_c", np.nan)
    s2_t = obs.get("s2_temp_c_at_t_avail", np.nan)
    cur_temp = obs.get("internal_temp_c", np.nan)
    min_c = float(obs.get("min_c", np.nan))
    max_c = float(obs.get("max_c", np.nan))

    s1_valid = pd.notna(s1_t)
    s2_valid = pd.notna(s2_t)
    cur_valid = pd.notna(cur_temp)

    # Check actual excursion and S1/S2 excursion disagreement
    s1_exc = bool(s1_valid and pd.notna(min_c) and pd.notna(max_c) and (float(s1_t) > max_c or float(s1_t) < min_c))
    s2_exc = bool(s2_valid and pd.notna(min_c) and pd.notna(max_c) and (float(s2_t) > max_c or float(s2_t) < min_c))
    cur_exc = bool(cur_valid and pd.notna(min_c) and pd.notna(max_c) and (float(cur_temp) > max_c or float(cur_temp) < min_c))
    excursion_conflict = bool(s1_valid and s2_valid and (s1_exc != s2_exc))
    actual_excursion = bool((cur_exc and not excursion_conflict) or (s1_exc and s2_exc))

    # Do not fabricate a risk percentage when no valid temperature data is available
    if reliability == "unavailable" or not cur_valid:
        excursion_prob = None
        risk_pct = None
        severity = "High"
        guardrail_flag = False
        contributing_factors = ["Sensor data unavailable or too stale for reliable ML prediction."]
        pred_ts = obs.get("prediction_time_utc", obs.get("ts_utc", pd.NaT))
    else:
        pred_out = predict_excursion(obs, pred_bundle, cfg=cfg)
        excursion_prob = pred_out["excursion_probability"]
        risk_pct = pred_out["risk_percentage"]
        guardrail_flag = pred_out["lower_temp_guardrail_flag"]
        pred_ts = pred_out["prediction_timestamp"]

        severity = classify_base_risk_band(risk_pct, cfg)

        # Independent severity rules
        if actual_excursion:
            severity = _max_severity(severity, "Critical")
        elif excursion_conflict:
            severity = _max_severity(severity, "High")

        if guardrail_flag:
            g_det = pred_out["lower_temp_guardrail_details"]
            severity = _max_severity(severity, "Critical" if g_det["is_actual_lower_breach"] else "High")

        if "equipment_risk" in anomaly_types:
            severity = _max_severity(severity, "High")
            if risk_pct >= 70.0:
                severity = "Critical"

        if "cooling_instability" in anomaly_types or "sensor_anomaly" in anomaly_types:
            severity = _max_severity(severity, "Medium")

        if reliability in ("degraded_single_source", "delayed"):
            severity = _max_severity(severity, "Medium")

        # SHAP explanation when explainer or model is available
        exp = explain_prediction(obs, pred_bundle, explainer=explainer, top_k=4)
        contributing_factors = list(exp["human_readable_reasons"])
        if guardrail_flag:
            contributing_factors.insert(0, pred_out["lower_temp_guardrail_details"]["reason"])

    for r in anom_out["supporting_reasons"]:
        if r not in contributing_factors:
            contributing_factors.append(r)

    veh_id = obs.get("vehicle_id", pd.NA)
    eq_id = obs.get("equipment_id", pd.NA)
    if pd.isna(eq_id) and pd.notna(veh_id) and str(veh_id).startswith("VH"):
        eq_id = "RF" + str(veh_id)[2:]

    rec_action = _select_recommended_action(
        actual_excursion,
        excursion_conflict,
        guardrail_flag,
        anomaly_types,
        reliability,
        severity,
        obs.get("door_open", np.nan),
    )

    return {
        "shipment_id": obs.get("shipment_id", pd.NA),
        "vehicle_id": veh_id,
        "equipment_id": eq_id,
        "product": obs.get("product", pd.NA),
        "current_temperature": round(float(cur_temp), 2) if cur_valid else None,
        "min_permissible_temp": min_c if pd.notna(min_c) else None,
        "max_permissible_temp": max_c if pd.notna(max_c) else None,
        "excursion_probability": excursion_prob,
        "risk_percentage": risk_pct,
        "operational_severity": severity,
        "anomaly_score": anom_out["anomaly_score"],
        "anomaly_flag": anom_out["anomaly_flag"],
        "detected_anomaly_types": anomaly_types,
        "data_reliability": reliability,
        "prediction_timestamp": pred_ts,
        "main_contributing_factors": contributing_factors[:6],
        "recommended_action": rec_action,
        "actual_excursion": actual_excursion,
        "excursion_sensor_conflict": excursion_conflict,
        "lower_temp_guardrail_flag": guardrail_flag,
        "anomaly_reasons": anom_out["supporting_reasons"],
    }


def reassess_shipment_timeline(
    shipment_df: pd.DataFrame,
    pred_bundle: Dict[str, Any],
    anomaly_bundle: Dict[str, Any],
    explainer: Any | None = None,
    cfg: Dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Replay a shipment's processed telemetry in prediction_time_utc order for dynamic risk reassessment."""
    cfg = cfg or load_config()
    sort_col = "prediction_time_utc" if "prediction_time_utc" in shipment_df.columns else "ts_utc"
    ordered = shipment_df.sort_values([sort_col, "ts_utc"]).reset_index(drop=True)
    records = [
        assess_shipment_risk(ordered.iloc[i], pred_bundle, anomaly_bundle, explainer=explainer, cfg=cfg)
        for i in range(len(ordered))
    ]
    return pd.DataFrame(records)


def prioritize_shipments(assessments: List[Dict[str, Any]]) -> pd.DataFrame:
    """Rank active shipments by severity, violation, data-reliability urgency, probability, and anomalies."""
    if not assessments:
        return pd.DataFrame()

    rows = []
    for a in assessments:
        sev_rank = SEVERITY_ORDER.get(a["operational_severity"], 0)
        violation_flag = int(
            bool(a.get("actual_excursion"))
            or bool(a.get("excursion_sensor_conflict"))
            or bool(a.get("lower_temp_guardrail_flag"))
        )
        # Missing/unavailable telemetry gets urgency priority rather than sinking to the bottom
        unavail_urgency = 1 if a["data_reliability"] == "unavailable" else 0
        prob_sort = float(a["excursion_probability"]) if a["excursion_probability"] is not None else 0.75
        eq_anom = 1 if "equipment_risk" in a["detected_anomaly_types"] else 0
        other_anom = 1 if len(a["detected_anomaly_types"]) > 0 else 0

        rows.append(
            {
                **a,
                "_sev_rank": sev_rank,
                "_violation_flag": violation_flag,
                "_unavail_urgency": unavail_urgency,
                "_prob_sort": prob_sort,
                "_eq_anom": eq_anom,
                "_other_anom": other_anom,
            }
        )

    ranked = (
        pd.DataFrame(rows)
        .sort_values(
            ["_sev_rank", "_violation_flag", "_prob_sort", "_eq_anom", "_unavail_urgency", "_other_anom", "anomaly_score"],
            ascending=[False, False, False, False, False, False, False],
        )
        .drop(columns=["_sev_rank", "_violation_flag", "_unavail_urgency", "_prob_sort", "_eq_anom", "_other_anom"])
        .reset_index(drop=True)
    )
    ranked.insert(0, "priority_rank", range(1, len(ranked) + 1))
    return ranked
