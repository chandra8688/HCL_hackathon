"""Phase 3: Causal Feature Engineering for Predictive (Model 1) and Anomaly Detection (Model 2)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd

from src.config import load_config, resolve_path


MODEL1_FEATURES: List[str] = [
    "internal_temp_c",
    "s1_temp_c",
    "s2_temp_c_at_t_avail",
    "s2_temp_c_latest_avail",
    "ambient_c",
    "humidity_pct",
    "compressor_util_pct",
    "door_open",
    "door_open_freq_30m",
    "door_open_count_60m",
    "speed_kmph",
    "refrigeration_fault_flag",
    "min_c",
    "max_c",
    "allowed_range_c",
    "dist_to_upper_limit_c",
    "dist_to_lower_limit_c",
    "min_margin_to_limit_c",
    "temp_pct_of_range",
    "is_currently_in_excursion",
    "ambient_minus_internal_c",
    "temp_lag_10m",
    "temp_lag_20m",
    "temp_lag_30m",
    "temp_change_10m",
    "temp_rate_c_per_min",
    "temp_trend_10m_c_per_min",
    "temp_trend_20m_c_per_min",
    "temp_trend_30m_c_per_min",
    "compressor_util_change_10m",
    "compressor_util_change_30m",
    "rolling_temp_mean_30m",
    "rolling_temp_std_30m",
    "rolling_temp_min_30m",
    "rolling_temp_max_30m",
    "rolling_temp_mean_60m",
    "rolling_temp_std_60m",
    "s1_s2_temp_diff_avail_c",
    "s1_s2_abs_diff_avail_c",
    "s1_s2_latest_abs_diff_c",
    "s1_missing_flag",
    "s2_missing_or_unarrived_flag",
    "s2_temp_missing_flag",
    "time_since_last_s1_reading_min",
    "time_since_last_s2_reading_min",
    "s1_arrival_delay_min",
    "s2_arrival_delay_avail_min",
    "causal_window_reading_count_30m",
]

MODEL2_FEATURES: List[str] = [
    "internal_temp_c",
    "temp_jump_10m_abs",
    "temp_rate_c_per_min",
    "rolling_temp_std_30m",
    "rolling_temp_std_60m",
    "temp_detrended_fluctuation_30m",
    "temp_trend_residual_30m",
    "s1_s2_abs_diff_avail_c",
    "s1_s2_latest_abs_diff_c",
    "compressor_util_pct",
    "compressor_util_change_10m",
    "compressor_util_change_30m",
    "temp_change_per_comp_change",
    "cooling_stress_index",
    "door_open",
    "door_open_freq_30m",
    "ambient_c",
    "ambient_minus_internal_c",
    "humidity_pct",
    "refrigeration_fault_flag",
    "time_since_last_s1_reading_min",
    "time_since_last_s2_reading_min",
    "is_monitoring_gap_rule",
]


def _ols_slope_c_per_min(times_min: np.ndarray, temps: np.ndarray) -> float:
    """Compute ordinary least-squares slope in °C/min over >= 2 points."""
    if len(times_min) < 2:
        return np.nan
    x = times_min - times_min[0]
    if np.allclose(x, x[0]):
        return np.nan
    x_mean = x.mean()
    y_mean = temps.mean()
    denom = np.sum((x - x_mean) ** 2)
    if denom <= 1e-12:
        return np.nan
    return float(np.sum((x - x_mean) * (temps - y_mean)) / denom)


def _compute_shipment_causal_features(grp: pd.DataFrame, gap_thresh_min: float) -> pd.DataFrame:
    """Compute strictly causal features for one shipment respecting both ts_utc and rec_utc."""
    grp = grp.sort_values("ts_utc").reset_index(drop=True)
    n = len(grp)

    ts_ns = grp["ts_utc"].to_numpy(dtype="datetime64[ns]")
    s1_rec_ns = grp["s1_rec_utc"].to_numpy(dtype="datetime64[ns]")
    s2_rec_ns = grp["s2_rec_utc"].to_numpy(dtype="datetime64[ns]")
    pred_ns = grp["prediction_time_utc"].to_numpy(dtype="datetime64[ns]")

    s1_temp = grp["s1_temp_c"].to_numpy(dtype=float)
    s2_temp = grp["s2_temp_c"].to_numpy(dtype=float)
    s1_comp = grp["s1_compressor_util_pct"].to_numpy(dtype=float)
    s2_comp = grp["s2_compressor_util_pct"].to_numpy(dtype=float)
    s1_amb = grp["s1_ambient_c"].to_numpy(dtype=float)
    s2_amb = grp["s2_ambient_c"].to_numpy(dtype=float)
    s1_hum = grp["s1_humidity_pct"].to_numpy(dtype=float)
    s2_hum = grp["s2_humidity_pct"].to_numpy(dtype=float)
    s1_spd = grp["s1_speed_kmph"].to_numpy(dtype=float)
    s2_spd = grp["s2_speed_kmph"].to_numpy(dtype=float)
    s1_door = grp["s1_door_open"].to_numpy(dtype=float)
    s2_door = grp["s2_door_open"].to_numpy(dtype=float)
    s1_fault = grp["s1_is_refrigeration_fault"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    s2_fault = grp["s2_is_cooling_fault"].astype("boolean").fillna(False).to_numpy(dtype=bool)
    s1_delay = grp["s1_arrival_delay_min"].to_numpy(dtype=float)
    s2_delay = grp["s2_arrival_delay_min"].to_numpy(dtype=float)
    min_c = grp["min_c"].to_numpy(dtype=float)
    max_c = grp["max_c"].to_numpy(dtype=float)

    rows: List[Dict[str, Any]] = []
    for i in range(n):
        t_i = ts_ns[i]
        p_i = pred_ns[i]

        # Indices j <= i whose S1 reading has arrived by prediction_time p_i
        s1_avail_mask = np.zeros(n, dtype=bool)
        s2_avail_mask = np.zeros(n, dtype=bool)
        for j in range(i + 1):
            if not np.isnat(s1_rec_ns[j]) and s1_rec_ns[j] <= p_i:
                s1_avail_mask[j] = True
            if not np.isnat(s2_rec_ns[j]) and s2_rec_ns[j] <= p_i:
                s2_avail_mask[j] = True

        s2_at_t_avail = s2_avail_mask[i]
        s2_t_avail_val = s2_temp[i] if (s2_at_t_avail and not np.isnan(s2_temp[i])) else np.nan

        # Primary current sensor values available at p_i
        cur_s1_temp = s1_temp[i] if s1_avail_mask[i] else np.nan
        cur_internal_temp = cur_s1_temp if not np.isnan(cur_s1_temp) else s2_t_avail_val
        cur_amb = s1_amb[i] if (s1_avail_mask[i] and not np.isnan(s1_amb[i])) else (s2_amb[i] if s2_at_t_avail else np.nan)
        cur_hum = s1_hum[i] if (s1_avail_mask[i] and not np.isnan(s1_hum[i])) else (s2_hum[i] if s2_at_t_avail else np.nan)
        cur_comp = s1_comp[i] if (s1_avail_mask[i] and not np.isnan(s1_comp[i])) else (s2_comp[i] if s2_at_t_avail else np.nan)
        cur_spd = s1_spd[i] if (s1_avail_mask[i] and not np.isnan(s1_spd[i])) else (s2_spd[i] if s2_at_t_avail else np.nan)
        cur_door = s1_door[i] if (s1_avail_mask[i] and not np.isnan(s1_door[i])) else (s2_door[i] if s2_at_t_avail else np.nan)
        cur_fault = float((s1_avail_mask[i] and s1_fault[i]) or (s2_at_t_avail and s2_fault[i]))

        # Latest already-arrived S2 temperature (could be j <= i)
        s2_valid_idx = np.where(s2_avail_mask & ~np.isnan(s2_temp))[0]
        s2_latest_val = s2_temp[s2_valid_idx[-1]] if len(s2_valid_idx) > 0 else np.nan

        # Time since last prior arrived S1 and S2 readings (strictly j < i)
        s1_prev_idx = np.where(s1_avail_mask[:i] & ~np.isnan(s1_temp[:i]))[0]
        s2_prev_idx = np.where(s2_avail_mask[:i] & ~np.isnan(s2_temp[:i]))[0]
        time_since_last_s1 = (
            float((t_i - ts_ns[s1_prev_idx[-1]]) / np.timedelta64(1, "m")) if len(s1_prev_idx) > 0 else np.nan
        )
        time_since_last_s2 = (
            float((t_i - ts_ns[s2_prev_idx[-1]]) / np.timedelta64(1, "m")) if len(s2_prev_idx) > 0 else np.nan
        )

        # Build causal temperature series (using S1 when available, else S2 if available)
        avail_times_min: List[float] = []
        avail_temps: List[float] = []
        avail_comps: List[float] = []
        avail_doors: List[float] = []
        temp_by_lag: Dict[int, float] = {}
        comp_by_lag: Dict[int, float] = {}

        for j in range(i + 1):
            t_val = np.nan
            c_val = np.nan
            d_val = np.nan
            if s1_avail_mask[j] and not np.isnan(s1_temp[j]):
                t_val = s1_temp[j]
            elif s2_avail_mask[j] and not np.isnan(s2_temp[j]):
                t_val = s2_temp[j]
            if s1_avail_mask[j] and not np.isnan(s1_comp[j]):
                c_val = s1_comp[j]
            elif s2_avail_mask[j] and not np.isnan(s2_comp[j]):
                c_val = s2_comp[j]
            if s1_avail_mask[j] and not np.isnan(s1_door[j]):
                d_val = s1_door[j]
            elif s2_avail_mask[j] and not np.isnan(s2_door[j]):
                d_val = s2_door[j]

            age_min = int(round(float((t_i - ts_ns[j]) / np.timedelta64(1, "m"))))
            if not np.isnan(t_val):
                avail_times_min.append(float(-age_min))
                avail_temps.append(t_val)
                temp_by_lag[age_min] = t_val
            if not np.isnan(c_val):
                avail_comps.append(c_val)
                comp_by_lag[age_min] = c_val
            if not np.isnan(d_val) and age_min <= 60:
                avail_doors.append((age_min, d_val))

        t_arr = np.asarray(avail_times_min, dtype=float)
        y_arr = np.asarray(avail_temps, dtype=float)

        def _window_temps(win_min: int) -> Tuple[np.ndarray, np.ndarray]:
            if len(t_arr) == 0:
                return np.array([]), np.array([])
            mask = t_arr >= -float(win_min)
            return t_arr[mask], y_arr[mask]

        t30, y30 = _window_temps(30)
        t20, y20 = _window_temps(20)
        t10, y10 = _window_temps(10)
        t60, y60 = _window_temps(60)

        # Prior causal temperature (excluding current tick i)
        prior_mask = t_arr < 0
        if np.any(prior_mask) and not np.isnan(cur_internal_temp):
            last_prior_t = t_arr[prior_mask][-1]
            last_prior_y = y_arr[prior_mask][-1]
            temp_change_10m = float(cur_internal_temp - last_prior_y)
            dt_prior = abs(float(last_prior_t))
            temp_rate = float(temp_change_10m / dt_prior) if dt_prior > 0 else np.nan
        else:
            temp_change_10m = np.nan
            temp_rate = np.nan

        # Trend residual: extrapolate OLS from strictly prior 30m points if >=2 points exist
        prior_30_mask = (t_arr >= -30.0) & (t_arr < 0.0)
        if np.sum(prior_30_mask) >= 2 and not np.isnan(cur_internal_temp):
            pt = t_arr[prior_30_mask]
            py = y_arr[prior_30_mask]
            slope_prior = _ols_slope_c_per_min(pt, py)
            if not np.isnan(slope_prior):
                pred_cur = py.mean() + slope_prior * (0.0 - pt.mean())
                trend_resid = float(cur_internal_temp - pred_cur)
            else:
                trend_resid = np.nan
        else:
            trend_resid = np.nan

        rolling_mean_30 = float(np.mean(y30)) if len(y30) > 0 else np.nan
        rolling_std_30 = float(np.std(y30, ddof=1)) if len(y30) > 1 else 0.0 if len(y30) == 1 else np.nan
        rolling_min_30 = float(np.min(y30)) if len(y30) > 0 else np.nan
        rolling_max_30 = float(np.max(y30)) if len(y30) > 0 else np.nan
        rolling_mean_60 = float(np.mean(y60)) if len(y60) > 0 else np.nan
        rolling_std_60 = float(np.std(y60, ddof=1)) if len(y60) > 1 else 0.0 if len(y60) == 1 else np.nan

        trend_10 = _ols_slope_c_per_min(t10, y10)
        trend_20 = _ols_slope_c_per_min(t20, y20)
        trend_30 = _ols_slope_c_per_min(t30, y30)

        comp_change_10 = float(cur_comp - comp_by_lag[10]) if (not np.isnan(cur_comp) and 10 in comp_by_lag) else np.nan
        comp_change_30 = float(cur_comp - comp_by_lag[30]) if (not np.isnan(cur_comp) and 30 in comp_by_lag) else np.nan

        doors_30 = [d for age, d in avail_doors if age <= 30]
        doors_60 = [d for _, d in avail_doors]
        door_freq_30 = float(np.mean(doors_30)) if len(doors_30) > 0 else np.nan
        door_count_60 = float(np.sum(doors_60)) if len(doors_60) > 0 else np.nan

        lo, hi = min_c[i], max_c[i]
        rng = float(hi - lo)
        dist_hi = float(hi - cur_internal_temp) if not np.isnan(cur_internal_temp) else np.nan
        dist_lo = float(cur_internal_temp - lo) if not np.isnan(cur_internal_temp) else np.nan
        min_margin = float(min(dist_hi, dist_lo)) if not (np.isnan(dist_hi) or np.isnan(dist_lo)) else np.nan
        pct_rng = float((cur_internal_temp - lo) / rng) if (not np.isnan(cur_internal_temp) and rng > 0) else np.nan
        in_exc = float((cur_internal_temp > hi) or (cur_internal_temp < lo)) if not np.isnan(cur_internal_temp) else np.nan

        s1_s2_diff_avail = float(cur_s1_temp - s2_t_avail_val) if not (np.isnan(cur_s1_temp) or np.isnan(s2_t_avail_val)) else np.nan
        s1_s2_latest_abs = float(abs(cur_s1_temp - s2_latest_val)) if not (np.isnan(cur_s1_temp) or np.isnan(s2_latest_val)) else np.nan

        temp_per_comp = (
            float(temp_change_10m / (abs(comp_change_10) + 1.0))
            if not (np.isnan(temp_change_10m) or np.isnan(comp_change_10))
            else np.nan
        )
        cooling_stress = (
            float((cur_comp / 100.0) * max(trend_30, 0.0) * 100.0)
            if not (np.isnan(cur_comp) or np.isnan(trend_30))
            else np.nan
        )
        is_gap_rule = float(
            np.isnan(cur_s1_temp)
            or (not np.isnan(time_since_last_s1) and time_since_last_s1 > gap_thresh_min)
        )

        rows.append(
            {
                "shipment_id": grp["shipment_id"].iloc[i],
                "carrier_ref": grp["carrier_ref"].iloc[i],
                "vehicle_id": grp["vehicle_id"].iloc[i],
                "product": grp["product"].iloc[i],
                "ts_utc": grp["ts_utc"].iloc[i],
                "ts_ist": grp["ts_ist"].iloc[i],
                "prediction_time_utc": grp["prediction_time_utc"].iloc[i],
                "internal_temp_c": cur_internal_temp,
                "s1_temp_c": cur_s1_temp,
                "s2_temp_c_at_t_avail": s2_t_avail_val,
                "s2_temp_c_latest_avail": s2_latest_val,
                "ambient_c": cur_amb,
                "humidity_pct": cur_hum,
                "compressor_util_pct": cur_comp,
                "door_open": cur_door,
                "door_open_freq_30m": door_freq_30,
                "door_open_count_60m": door_count_60,
                "speed_kmph": cur_spd,
                "refrigeration_fault_flag": cur_fault,
                "min_c": lo,
                "max_c": hi,
                "allowed_range_c": rng,
                "dist_to_upper_limit_c": dist_hi,
                "dist_to_lower_limit_c": dist_lo,
                "min_margin_to_limit_c": min_margin,
                "temp_pct_of_range": pct_rng,
                "is_currently_in_excursion": in_exc,
                "ambient_minus_internal_c": float(cur_amb - cur_internal_temp) if not (np.isnan(cur_amb) or np.isnan(cur_internal_temp)) else np.nan,
                "temp_lag_10m": temp_by_lag.get(10, np.nan),
                "temp_lag_20m": temp_by_lag.get(20, np.nan),
                "temp_lag_30m": temp_by_lag.get(30, np.nan),
                "temp_change_10m": temp_change_10m,
                "temp_jump_10m_abs": abs(temp_change_10m) if not np.isnan(temp_change_10m) else np.nan,
                "temp_rate_c_per_min": temp_rate,
                "temp_trend_10m_c_per_min": trend_10,
                "temp_trend_20m_c_per_min": trend_20,
                "temp_trend_30m_c_per_min": trend_30,
                "compressor_util_change_10m": comp_change_10,
                "compressor_util_change_30m": comp_change_30,
                "rolling_temp_mean_30m": rolling_mean_30,
                "rolling_temp_std_30m": rolling_std_30,
                "rolling_temp_min_30m": rolling_min_30,
                "rolling_temp_max_30m": rolling_max_30,
                "rolling_temp_mean_60m": rolling_mean_60,
                "rolling_temp_std_60m": rolling_std_60,
                "temp_detrended_fluctuation_30m": float(cur_internal_temp - rolling_mean_30) if not (np.isnan(cur_internal_temp) or np.isnan(rolling_mean_30)) else np.nan,
                "temp_trend_residual_30m": trend_resid,
                "temp_change_per_comp_change": temp_per_comp,
                "cooling_stress_index": cooling_stress,
                "s1_s2_temp_diff_avail_c": s1_s2_diff_avail,
                "s1_s2_abs_diff_avail_c": abs(s1_s2_diff_avail) if not np.isnan(s1_s2_diff_avail) else np.nan,
                "s1_s2_latest_abs_diff_c": s1_s2_latest_abs,
                "s1_missing_flag": float(np.isnan(cur_s1_temp)),
                "s2_missing_or_unarrived_flag": float(np.isnan(s2_t_avail_val)),
                "s2_temp_missing_flag": float(grp["s2_temp_missing_flag"].iloc[i]),
                "time_since_last_s1_reading_min": time_since_last_s1,
                "time_since_last_s2_reading_min": time_since_last_s2,
                "s1_arrival_delay_min": s1_delay[i] if s1_avail_mask[i] else np.nan,
                "s2_arrival_delay_avail_min": s2_delay[i] if s2_at_t_avail else np.nan,
                "causal_window_reading_count_30m": int(len(y30)),
                "is_monitoring_gap_rule": is_gap_rule,
            }
        )
    return pd.DataFrame(rows)


def engineer_features(
    integrated_df: pd.DataFrame, cfg: Dict[str, Any] | None = None
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Generate separate causal feature datasets for Model 1 (Predictive) and Model 2 (Anomaly Detection)."""
    cfg = cfg or load_config()
    gap_thresh = float(cfg["time"]["monitoring_gap_threshold_min"])

    parts = [
        _compute_shipment_causal_features(grp, gap_thresh)
        for _, grp in integrated_df.groupby("shipment_id", sort=True)
    ]
    full_features = pd.concat(parts, ignore_index=True).sort_values(["shipment_id", "ts_utc"]).reset_index(drop=True)

    id_cols = ["shipment_id", "carrier_ref", "vehicle_id", "product", "ts_utc", "ts_ist", "prediction_time_utc"]
    model1_df = full_features[id_cols + MODEL1_FEATURES].copy()
    model2_df = full_features[id_cols + MODEL2_FEATURES].copy()
    return model1_df, model2_df
