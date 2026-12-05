"""Automated tests for Phase 7 Risk Assessment Engine."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.anomaly_detection import load_anomaly_model
from src.prediction import load_predictive_model, load_predictive_splits
from src.risk_engine import assess_shipment_risk, classify_base_risk_band, prioritize_shipments


def test_risk_bands_and_unavailable_data_handling() -> None:
    assert classify_base_risk_band(0.0) == "Low"
    assert classify_base_risk_band(29.9) == "Low"
    assert classify_base_risk_band(30.0) == "Medium"
    assert classify_base_risk_band(69.9) == "Medium"
    assert classify_base_risk_band(70.0) == "High"
    assert classify_base_risk_band(84.9) == "High"
    assert classify_base_risk_band(85.0) == "Critical"

    pred_bundle = load_predictive_model()
    anom_bundle = load_anomaly_model()
    sp = load_predictive_splits()
    base_obs = sp["df_test"].iloc[0].to_dict()

    # Missing both sensors -> risk_percentage must be None (not fabricated 0), severity High
    missing_obs = {
        **base_obs,
        "internal_temp_c": np.nan,
        "s1_temp_c": np.nan,
        "s2_temp_c_at_t_avail": np.nan,
        "s1_missing_flag": 1.0,
        "s2_temp_missing_flag": 1.0,
        "time_since_last_s1_reading_min": 40.0,
    }
    res_miss = assess_shipment_risk(missing_obs, pred_bundle, anom_bundle)
    assert res_miss["risk_percentage"] is None
    assert res_miss["data_reliability"] == "unavailable"
    assert res_miss["operational_severity"] == "High"

    # Low-risk reliable shipment vs missing-data shipment prioritization
    normal_obs = {**base_obs, "s1_missing_flag": 0.0, "s2_temp_missing_flag": 0.0, "s1_arrival_delay_min": 1.0}
    res_norm = assess_shipment_risk(normal_obs, pred_bundle, anom_bundle)
    ranked = prioritize_shipments([res_norm, res_miss])
    assert ranked.iloc[0]["data_reliability"] == "unavailable"


def test_actual_excursion_and_sensor_conflict_severity() -> None:
    pred_bundle = load_predictive_model()
    anom_bundle = load_anomaly_model()
    sp = load_predictive_splits()
    base_obs = sp["df_test"].iloc[0].to_dict()

    # Actual upper excursion -> Critical
    exc_obs = {**base_obs, "internal_temp_c": base_obs["max_c"] + 1.0, "s1_temp_c": base_obs["max_c"] + 1.0, "s2_temp_c_at_t_avail": base_obs["max_c"] + 0.9}
    res_exc = assess_shipment_risk(exc_obs, pred_bundle, anom_bundle)
    assert res_exc["actual_excursion"] is True
    assert res_exc["operational_severity"] == "Critical"

    # Conflicting S1 vs S2 excursion -> excursion_sensor_conflict flagged, severity >= High
    conf_obs = {**base_obs, "internal_temp_c": base_obs["max_c"] + 2.0, "s1_temp_c": base_obs["max_c"] + 2.0, "s2_temp_c_at_t_avail": base_obs["min_c"] + 1.0, "s1_s2_abs_diff_avail_c": 6.0}
    res_conf = assess_shipment_risk(conf_obs, pred_bundle, anom_bundle)
    assert res_conf["excursion_sensor_conflict"] is True
    assert res_conf["operational_severity"] in ("High", "Critical")
