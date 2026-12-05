"""Automated tests for target generation, anomaly reference labels, and leakage-free splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.data_split import run_phase3_pipeline
from src.label_generation import generate_excursion_targets


def test_target_generation_uncertainty_policies() -> None:
    cfg = load_config()
    # 6 ticks:
    # t=0 (00:00): next 3 ticks (00:10, 00:20, 00:30) all normal -> label 0
    # t=1 (00:10): t=00:40 has BOTH missing -> uncertain_missing_future (NaN)
    # t=2 (00:20): t=00:50 has major conflict (28.5 vs 5.1) -> uncertain_missing/conflict (NaN)
    ts = pd.date_range("2026-11-20 00:00:00", periods=6, freq="10min")
    df = pd.DataFrame(
        {
            "shipment_id": ["SH9999"] * 6,
            "ts_utc": ts,
            "min_c": [2.0] * 6,
            "max_c": [8.0] * 6,
            "s1_temp_c": [5.0, 5.1, 5.2, 5.3, np.nan, 28.5],
            "s2_temp_c": [5.0, 5.1, 5.2, 5.3, np.nan, 5.1],
        }
    )
    t_df = generate_excursion_targets(df, cfg)
    assert t_df.loc[0, "target_excursion_30m"] == 0.0
    assert t_df.loc[0, "label_status"] == "valid_negative"

    assert np.isnan(t_df.loc[1, "target_excursion_30m"])
    assert t_df.loc[1, "label_status"] == "uncertain_missing_future"

    # At t=2, future window contains missing (t=4) AND conflict (t=5) -> marked uncertain, NEVER 0 or false 1
    assert np.isnan(t_df.loc[2, "target_excursion_30m"])
    assert t_df.loc[2, "label_status"] == "uncertain_sensor_conflict"

    # End of shipment without excursion -> uncertain_end_of_window
    assert np.isnan(t_df.loc[4, "target_excursion_30m"])
    assert t_df.loc[4, "label_status"] == "uncertain_end_of_window"


def test_prediction_time_anchored_horizon() -> None:
    cfg = load_config()
    # Measurement at 10:00 arrives at prediction_time_utc = 10:18 -> horizon is (10:18, 10:48]
    # Excursion at 10:10 occurred BEFORE prediction_time_utc (10:18), while 10:20..10:40 are normal -> target must be 0!
    ts = pd.to_datetime([
        "2026-11-20 10:00:00",
        "2026-11-20 10:10:00",
        "2026-11-20 10:20:00",
        "2026-11-20 10:30:00",
        "2026-11-20 10:40:00",
    ])
    pred_ts = pd.to_datetime([
        "2026-11-20 10:18:00",
        "2026-11-20 10:11:00",
        "2026-11-20 10:21:00",
        "2026-11-20 10:31:00",
        "2026-11-20 10:41:00",
    ])
    df = pd.DataFrame(
        {
            "shipment_id": ["SH9998"] * 5,
            "ts_utc": ts,
            "prediction_time_utc": pred_ts,
            "min_c": [2.0] * 5,
            "max_c": [8.0] * 5,
            "s1_temp_c": [5.0, 9.0, 5.2, 5.3, 5.4],
            "s2_temp_c": [5.0, 9.0, 5.2, 5.3, 5.4],
        }
    )
    t_df = generate_excursion_targets(df, cfg)
    assert t_df.loc[0, "target_excursion_30m"] == 0.0
    assert t_df.loc[0, "label_status"] == "valid_negative"


def test_full_phase3_pipeline_and_leakage_checks() -> None:
    res = run_phase3_pipeline()
    assert res["leakage"]["checks"]["all_passed"] is True
    m1 = res["model1_full"]
    assert set(m1["split"].unique()) == {"train", "val", "test"}

    # Positive excursion samples must exist in all 3 partitions
    valid = m1[m1["is_valid_supervised_label"]]
    for sp in ("train", "val", "test"):
        sub = valid[valid["split"] == sp]
        assert (sub["target_excursion_30m"] == 1).sum() > 0
        assert (sub["target_excursion_30m"] == 0).sum() > 0
