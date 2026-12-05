"""Automated tests for Phase 4 predictive models, inference, and lower-temperature guardrail."""

from __future__ import annotations

import numpy as np

from src.prediction import (
    check_lower_temperature_guardrail,
    load_predictive_model,
    load_predictive_splits,
    predict_excursion,
)


def test_lower_temperature_guardrail_synthetic_scenarios() -> None:
    # 1. Negative cooling trend projected below Min_C -> guardrail triggers
    cooling_drop = {
        "internal_temp_c": 2.3,
        "min_c": 2.0,
        "max_c": 8.0,
        "temp_trend_30m_c_per_min": -0.02,
        "causal_window_reading_count_30m": 4,
        "time_since_last_s1_reading_min": 10.0,
    }
    res_drop = check_lower_temperature_guardrail(cooling_drop)
    assert res_drop["lower_temp_guardrail_flag"] is True
    assert res_drop["is_actual_lower_breach"] is False
    assert np.isclose(res_drop["estimated_temp_30m"], 1.7)

    # 2. Actual lower breach -> guardrail triggers as actual breach
    actual_low = {
        "internal_temp_c": 1.6,
        "min_c": 2.0,
        "max_c": 8.0,
        "temp_trend_30m_c_per_min": -0.01,
        "causal_window_reading_count_30m": 4,
        "time_since_last_s1_reading_min": 10.0,
    }
    res_low = check_lower_temperature_guardrail(actual_low)
    assert res_low["lower_temp_guardrail_flag"] is True
    assert res_low["is_actual_lower_breach"] is True

    # 3. Stale data -> trend projection not trusted
    stale = {
        "internal_temp_c": 2.3,
        "min_c": 2.0,
        "max_c": 8.0,
        "temp_trend_30m_c_per_min": -0.02,
        "causal_window_reading_count_30m": 1,
        "time_since_last_s1_reading_min": 30.0,
    }
    res_stale = check_lower_temperature_guardrail(stale)
    assert res_stale["lower_temp_guardrail_flag"] is False
    assert res_stale["data_reliable_for_trend"] is False


def test_saved_predictive_model_load_and_predict_parity() -> None:
    bundle = load_predictive_model()
    sp = load_predictive_splits()
    row = sp["df_test"].iloc[0]
    pred1 = predict_excursion(row, bundle)
    pred2 = predict_excursion(sp["df_test"].iloc[[0]], bundle)

    assert 0.0 <= pred1["excursion_probability"] <= 1.0
    assert np.isclose(pred1["risk_percentage"], pred1["excursion_probability"] * 100.0, atol=0.01)
    assert pred1["excursion_probability"] == pred2["excursion_probability"]
    assert pred1["model_name"] == bundle["model_name"]
