"""Automated tests for Phase 2 Pipeline A (telemetry cleaning, mapping, integration)."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.config import load_config
from src.data_loader import discover_and_load_datasets
from src.preprocessing import (
    build_verified_shipment_mapping,
    clean_s1_telemetry,
    clean_s2_telemetry,
    integrate_telemetry,
)


def test_dedup_timezone_and_spike_preservation() -> None:
    cfg = load_config()
    tables = discover_and_load_datasets(config=cfg)["tables"]
    s1_clean, s1_stats = clean_s1_telemetry(tables["s1_telemetry"], cfg)
    s2_clean, s2_stats = clean_s2_telemetry(tables["s2_telemetry"], cfg)

    assert s1_stats["exact_duplicates_removed"] == 4
    assert s1_stats["remaining_key_duplicates"] == 0
    assert s2_stats["exact_duplicates_removed"] == 3
    assert s2_stats["remaining_key_duplicates"] == 0

    # UTC vs IST offset = 330 min
    diff_min = (s1_clean["ts_ist"] - s1_clean["ts_utc"]).dt.total_seconds().div(60)
    assert (diff_min == 330).all()

    # Missing S2 temperatures preserved as NaN (never filled with 0)
    assert s2_clean["s2_temp_c"].isna().sum() == 39
    assert (s2_clean.loc[s2_clean["s2_temp_missing_flag"], "s2_temp_c"].isna()).all()

    # Spikes (28.5C) preserved and flagged
    assert s1_clean["s1_is_potential_spike"].sum() == 4
    assert (s1_clean.loc[s1_clean["s1_is_potential_spike"], "s1_temp_c"] == 28.5).all()


def test_verified_mapping_and_clock_skew_integration() -> None:
    cfg = load_config()
    tables = discover_and_load_datasets(config=cfg)["tables"]
    s1_clean, _ = clean_s1_telemetry(tables["s1_telemetry"], cfg)
    s2_clean, _ = clean_s2_telemetry(tables["s2_telemetry"], cfg)

    mapping = build_verified_shipment_mapping(s1_clean, s2_clean, cfg)
    assert len(mapping) == 48
    assert mapping["shipment_id"].is_unique
    assert mapping["carrier_ref"].is_unique

    skewed = sorted(mapping.loc[mapping["s2_clock_offset_min"] != 0, "shipment_id"].tolist())
    assert skewed == ["SH1013", "SH1026", "SH1039"]
    assert (mapping["door_mismatches"] == 0).all()

    integrated, stats = integrate_telemetry(s1_clean, s2_clean, mapping, cfg)
    assert len(integrated) == 48 * 42
    assert stats["door_status_conflict_rows"] == 0
    assert stats["shipment_status_conflict_rows"] == 12
    assert "s1_temp_c" in integrated.columns and "s2_temp_c" in integrated.columns
    assert np.isclose(
        integrated["s1_s2_temp_diff_c"].dropna(),
        (integrated["s1_temp_c"] - integrated["s2_temp_c"]).dropna(),
    ).all()
