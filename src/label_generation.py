"""Phase 3: Target Label Generation (Model 1) and Anomaly Evaluation Reference Labels (Model 2)."""

from __future__ import annotations

from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import load_config


def _compute_reference_temperature_row(
    s1_t: float,
    s2_t: float,
    agree_tol_c: float,
    major_conflict_c: float,
) -> Tuple[float, str, bool]:
    """Determine ground-truth compartment reference temperature from S1 and S2 readings.

    Policy:
      - Both present & |S1 - S2| <= agree_tol_c (0.5C): consensus mean.
      - Both present & agree_tol_c < |S1 - S2| <= major_conflict_c (3.0C): primary S1 (handles S2 -2C drift).
      - Both present & |S1 - S2| > major_conflict_c (3.0C): sensor conflict (NaN, conflict=True).
      - Single source present: use available sensor.
      - Neither present: NaN.
    """
    s1_ok = not np.isnan(s1_t)
    s2_ok = not np.isnan(s2_t)
    if s1_ok and s2_ok:
        diff = abs(s1_t - s2_t)
        if diff > major_conflict_c:
            return np.nan, "conflict_major", True
        if diff <= agree_tol_c:
            return 0.5 * (s1_t + s2_t), "consensus_mean", False
        return s1_t, "s1_primary_over_moderate_drift", False
    if s1_ok:
        return s1_t, "s1_only", False
    if s2_ok:
        return s2_t, "s2_only", False
    return np.nan, "both_missing", False


def generate_excursion_targets(
    integrated_df: pd.DataFrame, cfg: Dict[str, Any] | None = None
) -> pd.DataFrame:
    """Generate binary 30-minute future excursion target labels with explicit uncertainty tracking.

    Future temperatures are used strictly for target generation and never exposed as features.
    """
    cfg = cfg or load_config()
    horizon_min = int(cfg["feature_engineering"]["prediction_horizon_min"])
    step_min = int(cfg["time"]["expected_sampling_interval_min"])
    expected_steps = max(1, horizon_min // step_min)
    q_cfg = cfg["quality_and_anomalies"]
    agree_tol = float(q_cfg["sensor_agreement_tolerance_c"])
    major_conflict = float(q_cfg["sensor_major_conflict_c"])

    df = integrated_df.sort_values(["shipment_id", "ts_utc"]).reset_index(drop=True).copy()

    ref_vals: List[float] = []
    ref_sources: List[str] = []
    tick_conflicts: List[bool] = []
    for row in df.itertuples(index=False):
        r_t, r_src, conf = _compute_reference_temperature_row(
            float(row.s1_temp_c) if pd.notna(row.s1_temp_c) else np.nan,
            float(row.s2_temp_c) if pd.notna(row.s2_temp_c) else np.nan,
            agree_tol,
            major_conflict,
        )
        ref_vals.append(r_t)
        ref_sources.append(r_src)
        tick_conflicts.append(conf)

    df["ref_temp_c"] = ref_vals
    df["ref_temp_source"] = ref_sources
    df["ref_tick_conflict"] = tick_conflicts
    df["ref_is_excursion"] = (
        df["ref_temp_c"].notna() & ((df["ref_temp_c"] > df["max_c"]) | (df["ref_temp_c"] < df["min_c"]))
    )

    targets: List[float] = []
    statuses: List[str] = []
    n_future_valid: List[int] = []
    excursion_dirs: List[str] = []

    for _, grp in df.groupby("shipment_id", sort=False):
        grp = grp.sort_values("ts_utc")
        ts_arr = grp["ts_utc"].to_numpy(dtype="datetime64[ns]")
        pred_arr = (
            grp["prediction_time_utc"].to_numpy(dtype="datetime64[ns]")
            if "prediction_time_utc" in grp.columns
            else ts_arr
        )
        ref_t = grp["ref_temp_c"].to_numpy(dtype=float)
        ref_exc = grp["ref_is_excursion"].to_numpy(dtype=bool)
        conf_arr = grp["ref_tick_conflict"].to_numpy(dtype=bool)
        min_arr = grp["min_c"].to_numpy(dtype=float)
        max_arr = grp["max_c"].to_numpy(dtype=float)
        m = len(grp)

        for i in range(m):
            # Step 0.1: Anchor 30-min prediction horizon at actual prediction_time_utc
            t_anchor = pred_arr[i] if not np.isnat(pred_arr[i]) else ts_arr[i]
            hi_bound = t_anchor + np.timedelta64(horizon_min, "m")
            fut_idx = [j for j in range(i + 1, m) if (ts_arr[j] > t_anchor) and (ts_arr[j] <= hi_bound)]

            valid_cnt = int(sum(1 for j in fut_idx if not np.isnan(ref_t[j])))
            n_future_valid.append(valid_cnt)

            any_exc = any(ref_exc[j] for j in fut_idx)
            any_conf = any(conf_arr[j] for j in fut_idx)
            any_missing = any((np.isnan(ref_t[j]) and not conf_arr[j]) for j in fut_idx)

            if any_exc:
                targets.append(1.0)
                above = any((not np.isnan(ref_t[j]) and ref_t[j] > max_arr[j]) for j in fut_idx)
                below = any((not np.isnan(ref_t[j]) and ref_t[j] < min_arr[j]) for j in fut_idx)
                excursion_dirs.append("both" if (above and below) else "above_max" if above else "below_min")
                statuses.append("valid_positive" if len(fut_idx) >= expected_steps else "valid_positive_partial_end")
            elif len(fut_idx) < expected_steps:
                targets.append(np.nan)
                excursion_dirs.append("none")
                statuses.append("uncertain_end_of_window")
            elif any_conf:
                targets.append(np.nan)
                excursion_dirs.append("none")
                statuses.append("uncertain_sensor_conflict")
            elif any_missing:
                targets.append(np.nan)
                excursion_dirs.append("none")
                statuses.append("uncertain_missing_future")
            else:
                targets.append(0.0)
                excursion_dirs.append("none")
                statuses.append("valid_negative")

    return pd.DataFrame(
        {
            "shipment_id": df["shipment_id"],
            "ts_utc": df["ts_utc"],
            "ref_temp_c": df["ref_temp_c"],
            "ref_temp_source": df["ref_temp_source"],
            "target_excursion_30m": targets,
            "label_status": statuses,
            "future_excursion_direction": excursion_dirs,
            "future_valid_readings_count": n_future_valid,
            "is_valid_supervised_label": pd.Series(targets).notna().to_numpy(),
        }
    )


def generate_anomaly_reference_labels(
    integrated_df: pd.DataFrame,
    s1_alert_summary: pd.DataFrame,
    s2_incidents: pd.DataFrame,
    cfg: Dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Create a separate reference dataset for evaluating unsupervised anomaly detection (Model 2).

    Matches S1 Alert Activity (in-window only) and S2 Carrier Incidents to telemetry rows and
    distinguishes verified_anomaly, suspected_anomaly, verified_normal, and unlabeled.
    """
    cfg = cfg or load_config()
    q_cfg = cfg["quality_and_anomalies"]
    agree_tol = float(q_cfg["sensor_agreement_tolerance_c"])
    major_conflict = float(q_cfg["sensor_major_conflict_c"])
    high_comp = float(q_cfg["high_compressor_util_pct"])

    df = integrated_df.sort_values(["shipment_id", "ts_utc"]).reset_index(drop=True).copy()
    in_win_alerts = s1_alert_summary[s1_alert_summary["in_telemetry_window"]].copy()

    records: List[Dict[str, Any]] = []
    for row in df.itertuples(index=False):
        sh = row.shipment_id
        ts = row.ts_utc

        # Match in-window S1 alerts within +/- 20 min
        a_cand = in_win_alerts[in_win_alerts["shipment_id"] == sh]
        matched_a = None
        if len(a_cand) > 0:
            diffs = (a_cand["created_utc"] - ts).abs().dt.total_seconds() / 60.0
            if diffs.min() <= 20.0:
                matched_a = a_cand.loc[diffs.idxmin()]

        # Match S2 Carrier Incidents within +/- 20 min
        i_cand = s2_incidents[s2_incidents["shipment_id"] == sh]
        matched_i = None
        if len(i_cand) > 0:
            diffs_i = (i_cand["event_utc"] - ts).abs().dt.total_seconds() / 60.0
            if diffs_i.min() <= 20.0:
                matched_i = i_cand.loc[diffs_i.idxmin()]

        s1_t = float(row.s1_temp_c) if pd.notna(row.s1_temp_c) else np.nan
        s2_t = float(row.s2_temp_c) if pd.notna(row.s2_temp_c) else np.nan
        abs_diff = abs(s1_t - s2_t) if not (np.isnan(s1_t) or np.isnan(s2_t)) else np.nan

        is_spike = bool(row.is_sensor_conflict_major)
        is_gap = bool(row.is_any_monitoring_gap)
        comp_val = float(row.s1_compressor_util_pct) if pd.notna(row.s1_compressor_util_pct) else (
            float(row.s2_compressor_util_pct) if pd.notna(row.s2_compressor_util_pct) else np.nan
        )
        is_eq_fault = bool(row.is_any_equipment_fault) or (
            not np.isnan(comp_val) and comp_val >= high_comp and (matched_i is not None and matched_i["incident_category"] == "cooling_equipment")
        )
        ref_t, _, _ = _compute_reference_temperature_row(s1_t, s2_t, agree_tol, major_conflict)
        is_exc = bool(not np.isnan(ref_t) and ((ref_t > row.max_c) or (ref_t < row.min_c)))

        is_mod_drift = bool(not np.isnan(abs_diff) and (agree_tol < abs_diff <= major_conflict))
        is_status_lag = bool(row.is_shipment_status_conflict) or bool(row.is_cooling_status_conflict)

        # Classify strictly without blindly assuming alerts == anomaly or no-alert == normal
        if is_spike:
            eval_label = "verified_anomaly"
            anom_cat = "sensor_anomaly"
        elif is_eq_fault:
            eval_label = "verified_anomaly"
            anom_cat = "equipment_risk"
        elif is_gap:
            eval_label = "verified_anomaly"
            anom_cat = "monitoring_gap"
        elif is_exc and (matched_i is not None or (matched_a is not None and matched_a["alert_type_std"] == "Actual Excursion")):
            eval_label = "verified_anomaly"
            anom_cat = "excursion"
        elif is_exc:
            eval_label = "suspected_anomaly"
            anom_cat = "excursion"
        elif is_mod_drift:
            eval_label = "suspected_anomaly"
            anom_cat = "sensor_anomaly"
        elif is_status_lag or (matched_i is not None) or (matched_a is not None):
            eval_label = "suspected_anomaly"
            anom_cat = (
                "cooling_instability"
                if (matched_i is not None and matched_i["incident_category"] == "cooling_equipment")
                else "status_conflict"
                if is_status_lag
                else "incident_linked"
            )
        elif (
            not np.isnan(s1_t)
            and not np.isnan(s2_t)
            and not np.isnan(abs_diff)
            and abs_diff <= agree_tol
            and (row.min_c <= ref_t <= row.max_c)
            and not is_eq_fault
            and not is_gap
        ):
            eval_label = "verified_normal"
            anom_cat = "none"
        else:
            eval_label = "unlabeled"
            anom_cat = "none"

        notes_parts = []
        if pd.notna(row.s2_incident_note):
            notes_parts.append(str(row.s2_incident_note))
        if matched_a is not None and pd.notna(matched_a["investigation_notes_combined"]):
            notes_parts.append(str(matched_a["investigation_notes_combined"]))
        if matched_i is not None and pd.notna(matched_i["event_details"]):
            notes_parts.append(str(matched_i["event_details"]))

        records.append(
            {
                "shipment_id": sh,
                "carrier_ref": row.carrier_ref,
                "vehicle_id": row.vehicle_id,
                "ts_utc": ts,
                "eval_label": eval_label,
                "anomaly_category": anom_cat,
                "matched_s1_alert_id": matched_a["alert_id"] if matched_a is not None else pd.NA,
                "matched_s1_alert_type": matched_a["alert_type_std"] if matched_a is not None else pd.NA,
                "matched_s2_carrier_alert_id": matched_i["carrier_alert_id"] if matched_i is not None else pd.NA,
                "matched_s2_event_type": matched_i["event_type_std"] if matched_i is not None else pd.NA,
                "incident_notes_ref": "; ".join(notes_parts) if notes_parts else pd.NA,
            }
        )

    return pd.DataFrame(records)
