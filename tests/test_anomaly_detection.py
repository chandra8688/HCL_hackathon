"""Automated tests for Phase 5 anomaly detection and physical rules."""

from __future__ import annotations

import numpy as np

from src.anomaly_detection import (
    classify_physical_anomalies,
    detect_anomalies,
    load_anomaly_model,
)
from src.model_evaluation import evaluate_synthetic_anomaly_scenarios
from src.config import load_config


def test_physical_anomaly_classification_rules() -> None:
    # Sensor disagreement
    r_sens = classify_physical_anomalies({"s1_s2_abs_diff_avail_c": 4.5, "s1_missing_flag": 0, "s2_temp_missing_flag": 0})
    assert "sensor_anomaly" in r_sens["rule_anomaly_types"]

    # High compressor alone with closed doors & falling temp should NOT trigger equipment_risk
    r_cool_ok = classify_physical_anomalies(
        {
            "refrigeration_fault_flag": 0,
            "compressor_util_pct": 90.0,
            "temp_trend_30m_c_per_min": -0.02,
            "door_open": 0.0,
            "door_open_freq_30m": 0.0,
        }
    )
    assert "equipment_risk" not in r_cool_ok["rule_anomaly_types"]

    # High compressor + rising temp + closed doors -> equipment_risk
    r_eq = classify_physical_anomalies(
        {
            "refrigeration_fault_flag": 0,
            "compressor_util_pct": 90.0,
            "temp_trend_30m_c_per_min": 0.04,
            "door_open": 0.0,
            "door_open_freq_30m": 0.0,
        }
    )
    assert "equipment_risk" in r_eq["rule_anomaly_types"]

    # Monitoring gap rule
    r_gap = classify_physical_anomalies(
        {"s1_missing_flag": 1, "s2_temp_missing_flag": 0, "time_since_last_s1_reading_min": 40.0}
    )
    assert "monitoring_gap" in r_gap["rule_anomaly_types"]
    assert r_gap["data_reliability_status"] == "degraded_single_source"


def test_saved_anomaly_model_and_synthetic_scenarios() -> None:
    cfg = load_config()
    bundle = load_anomaly_model(cfg)
    synth = evaluate_synthetic_anomaly_scenarios(bundle, cfg)
    by_name = synth.set_index("scenario")

    assert "sensor_anomaly" in by_name.loc["1_Sudden_Sensor_Spike", "detected_anomaly_types"]
    assert "sensor_anomaly" in by_name.loc["2_Persistent_Sensor_Offset", "detected_anomaly_types"]
    assert "equipment_risk" in by_name.loc["3_Rising_Temp_High_Compressor", "detected_anomaly_types"]
    assert "cooling_instability" in by_name.loc["4_Cooling_Oscillations", "detected_anomaly_types"]
    assert "monitoring_gap" in by_name.loc["5_Missing_Sensor_Readings", "detected_anomaly_types"]
    assert bool(by_name.loc["6_Normal_Refrigeration", "anomaly_flag"]) is False
