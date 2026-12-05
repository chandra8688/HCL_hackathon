"""Automated tests for Phase 3 causal feature engineering."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.feature_engineering import MODEL1_FEATURES, MODEL2_FEATURES, engineer_features


def _make_synthetic_integrated() -> pd.DataFrame:
    # 4 ticks for 1 shipment where tick 1 (09:20) arrives LATE (09:38) after tick 2 (09:30 -> 09:34)
    ts = pd.to_datetime(["2026-11-20 09:10:00", "2026-11-20 09:20:00", "2026-11-20 09:30:00", "2026-11-20 09:40:00"])
    s1_rec = pd.to_datetime(["2026-11-20 09:11:00", "2026-11-20 09:38:00", "2026-11-20 09:34:00", "2026-11-20 09:41:00"])
    # S2 at 09:30 arrives at 09:50 (after s1_rec 09:34 -> must be masked at 09:30 prediction time)
    s2_rec = pd.to_datetime(["2026-11-20 09:12:00", "2026-11-20 09:22:00", "2026-11-20 09:50:00", "2026-11-20 09:40:00"])
    return pd.DataFrame(
        {
            "shipment_id": ["SH9001"] * 4,
            "carrier_ref": ["CR9001"] * 4,
            "vehicle_id": ["VH900"] * 4,
            "product": ["Insulin B"] * 4,
            "min_c": [2.0] * 4,
            "max_c": [6.0] * 4,
            "ts_utc": ts,
            "ts_ist": ts + pd.Timedelta(minutes=330),
            "s1_rec_utc": s1_rec,
            "s2_rec_utc": s2_rec,
            "prediction_time_utc": s1_rec,
            "s1_temp_c": [4.0, 99.0, 5.0, 5.5],  # 99.0 at 09:20 arrives late at 09:38
            "s2_temp_c": [4.1, 4.2, 88.0, 5.4],  # 88.0 at 09:30 arrives late at 09:50
            "s1_ambient_c": [30.0] * 4,
            "s2_ambient_c": [30.5] * 4,
            "s1_humidity_pct": [50.0] * 4,
            "s2_humidity_pct": [51.0] * 4,
            "s1_compressor_util_pct": [45.0, 48.0, 50.0, 52.0],
            "s2_compressor_util_pct": [46.0, 47.0, 51.0, 53.0],
            "s1_speed_kmph": [30.0] * 4,
            "s2_speed_kmph": [31.0] * 4,
            "s1_door_open": [0, 0, 1, 0],
            "s2_door_open": [0, 0, 1, 0],
            "s1_is_refrigeration_fault": [False] * 4,
            "s2_is_cooling_fault": [False] * 4,
            "s1_arrival_delay_min": [1.0, 18.0, 4.0, 1.0],
            "s2_arrival_delay_min": [2.0, 2.0, 20.0, 0.0],
            "s2_temp_missing_flag": [False] * 4,
        }
    )


def test_out_of_order_arrival_causality() -> None:
    cfg = load_config()
    df = _make_synthetic_integrated()
    m1, m2 = engineer_features(df, cfg)

    # At tick index 2 (ts=09:30, pred=09:34):
    # S1 at 09:20 (99.0) arrived at 09:38 (> 09:34), so temp_lag_10m must NOT see 99.0!
    # Instead S2 at 09:20 (4.2) arrived at 09:22 (<= 09:34), so causal lag_10m falls back to 4.2.
    row_0930 = m1.iloc[2]
    assert row_0930["temp_lag_10m"] != 99.0
    assert np.isclose(row_0930["temp_lag_10m"], 4.2)

    # S2 at 09:30 (88.0) arrived at 09:50 (> 09:34), so s2_temp_c_at_t_avail must be NaN!
    assert np.isnan(row_0930["s2_temp_c_at_t_avail"])
    assert np.isclose(row_0930["s2_temp_c_latest_avail"], 4.2)

    # Shipment-specific limits respected (max_c=6.0 -> dist_to_upper = 6.0 - 5.0 = 1.0)
    assert np.isclose(row_0930["dist_to_upper_limit_c"], 1.0)
    assert np.isclose(row_0930["dist_to_lower_limit_c"], 3.0)

    # Zero forbidden target/risk columns in feature schemas
    forbidden = {"target_excursion_30m", "ref_temp_c", "predicted_risk_pct", "closed_utc"}
    assert len(set(MODEL1_FEATURES) & forbidden) == 0
    assert len(set(MODEL2_FEATURES) & forbidden) == 0
    assert len(m2) == 4
