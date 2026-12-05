"""Phase 5: Unsupervised Anomaly Detection (Isolation Forest, Residual Model, Physical Rules)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config, resolve_path
from src.feature_engineering import MODEL2_FEATURES


# Product-context-normalized features avoid flagging normal frozen shipments (-18C)
# merely because refrigerated/ambient shipments operate at +5C or +20C.
MODEL2_CONTEXT_FEATURES: List[str] = [
    c for c in MODEL2_FEATURES if c not in ("internal_temp_c", "ambient_minus_internal_c")
] + ["temp_pct_of_range", "min_margin_to_limit_c"]

RESIDUAL_INPUT_FEATURES: List[str] = [
    "temp_lag_10m",
    "temp_lag_20m",
    "temp_lag_30m",
    "compressor_util_pct",
    "compressor_util_change_10m",
    "ambient_c",
    "humidity_pct",
    "door_open",
    "door_open_freq_30m",
    "min_c",
    "max_c",
    "time_since_last_s1_reading_min",
]


def load_anomaly_splits(cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Load train, val, and test partitions for Model 2 along with Model 1 context and reference labels."""
    cfg = cfg or load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"], cfg)

    ref_df = pd.read_parquet(proc_dir / "model2_anomaly_eval_reference.parquet")
    m1_full = pd.read_parquet(proc_dir / "model1_features_targets.parquet")
    integ = pd.read_parquet(proc_dir / "integrated_telemetry.parquet")

    extra_m1_cols = [
        "shipment_id",
        "ts_utc",
        "min_c",
        "max_c",
        "temp_pct_of_range",
        "min_margin_to_limit_c",
        "temp_lag_10m",
        "temp_lag_20m",
        "temp_lag_30m",
        "temp_change_10m",
        "temp_trend_30m_c_per_min",
        "s1_arrival_delay_min",
        "s2_arrival_delay_avail_min",
        "s1_s2_temp_diff_avail_c",
        "causal_window_reading_count_30m",
    ]
    extra_integ_cols = [
        "shipment_id",
        "ts_utc",
        "s1_row_missing_flag",
        "s2_row_missing_flag",
        "s2_temp_missing_flag",
        "both_temp_missing_flag",
        "s1_refrigeration_status",
        "s2_cooling_status",
    ]

    splits: Dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        m2 = pd.read_parquet(proc_dir / f"model2_{split_name}.parquet")
        df = m2.merge(m1_full[extra_m1_cols], on=["shipment_id", "ts_utc"], how="left")
        df = df.merge(integ[extra_integ_cols], on=["shipment_id", "ts_utc"], how="left")
        df = df.merge(
            ref_df[
                [
                    "shipment_id",
                    "ts_utc",
                    "eval_label",
                    "anomaly_category",
                    "matched_s1_alert_id",
                    "matched_s2_carrier_alert_id",
                ]
            ],
            on=["shipment_id", "ts_utc"],
            how="left",
        )
        df = df.sort_values(["shipment_id", "ts_utc"]).reset_index(drop=True)
        splits[f"df_{split_name}"] = df

    return splits


def fit_statistical_baseline(
    train_df: pd.DataFrame, feature_cols: List[str] | None = None
) -> Dict[str, Any]:
    """Fit simple mean/std thresholds on training data for statistical z-score anomaly detection."""
    cols = feature_cols or [
        "temp_jump_10m_abs",
        "temp_detrended_fluctuation_30m",
        "rolling_temp_std_30m",
        "s1_s2_latest_abs_diff_c",
        "cooling_stress_index",
    ]
    means = train_df[cols].mean()
    stds = train_df[cols].std(ddof=1).replace(0, 1.0).fillna(1.0)
    return {"cols": cols, "means": means.to_dict(), "stds": stds.to_dict(), "z_threshold": 3.0}


def score_statistical_baseline(df: pd.DataFrame, stat_bundle: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Return max absolute z-score and anomaly flag (1=anomaly, 0=normal)."""
    cols = stat_bundle["cols"]
    z_mats = []
    for c in cols:
        vals = pd.to_numeric(df[c], errors="coerce").to_numpy(dtype=float)
        z = np.abs((vals - stat_bundle["means"][c]) / stat_bundle["stds"][c])
        z = np.where(np.isnan(z), 0.0, z)
        z_mats.append(z)
    max_z = np.max(np.vstack(z_mats), axis=0)
    flags = (max_z >= stat_bundle["z_threshold"]).astype(int)
    return max_z, flags


def fit_isolation_forest_candidate(
    train_df: pd.DataFrame,
    feature_cols: List[str],
    contamination: float = 0.08,
    normal_only: bool = False,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Fit train-only imputer + StandardScaler + Isolation Forest."""
    sub = train_df[train_df["eval_label"] == "verified_normal"] if normal_only else train_df
    preproc = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    X_tr = preproc.fit_transform(sub[feature_cols])
    iso = IsolationForest(
        n_estimators=150,
        contamination=contamination,
        random_state=random_state,
        n_jobs=1,
    )
    iso.fit(X_tr)
    return {
        "model_type": "IsolationForest",
        "preprocessor": preproc,
        "model": iso,
        "features": feature_cols,
        "contamination": contamination,
        "normal_only_train": normal_only,
        # Larger score = more anomalous (-decision_function)
        "score_threshold": 0.0,
    }


def score_isolation_forest(df: pd.DataFrame, bundle: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray]:
    """Score observations with Isolation Forest: larger anomaly_score means more abnormal."""
    X = bundle["preprocessor"].transform(df.reindex(columns=bundle["features"]))
    # sklearn: predict() -> 1 normal, -1 anomaly; decision_function() -> negative for anomalies
    raw_decision = bundle["model"].decision_function(X)
    anomaly_score = -raw_decision
    flags = (bundle["model"].predict(X) == -1).astype(int)
    return anomaly_score, flags


def fit_prediction_residual_model(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    random_state: int = 42,
) -> Dict[str, Any]:
    """Train RandomForestRegressor on normal training windows using strictly prior/operating inputs."""
    # Predominantly normal training rows with valid lag and current target temperature
    tr = train_df[
        (train_df["eval_label"] == "verified_normal")
        & train_df["internal_temp_c"].notna()
        & train_df["temp_lag_10m"].notna()
    ].copy()

    pipe = Pipeline(
        [
            ("imputer", SimpleImputer(strategy="median")),
            (
                "reg",
                RandomForestRegressor(
                    n_estimators=100,
                    max_depth=6,
                    min_samples_leaf=5,
                    random_state=random_state,
                    n_jobs=1,
                ),
            ),
        ]
    )
    pipe.fit(tr[RESIDUAL_INPUT_FEATURES], tr["internal_temp_c"].to_numpy(dtype=float))

    # Choose residual threshold on validation using 95th percentile of verified_normal validation residuals
    va_norm = val_df[
        (val_df["eval_label"] == "verified_normal")
        & val_df["internal_temp_c"].notna()
        & val_df["temp_lag_10m"].notna()
    ]
    expected_norm = pipe.predict(va_norm[RESIDUAL_INPUT_FEATURES])
    abs_res_norm = np.abs(va_norm["internal_temp_c"].to_numpy(dtype=float) - expected_norm)
    thresh = float(np.percentile(abs_res_norm, 95)) if len(abs_res_norm) > 0 else 1.5

    return {
        "model_type": "PredictionResidualRF",
        "model": pipe,
        "features": RESIDUAL_INPUT_FEATURES,
        "residual_threshold_c": round(thresh, 4),
    }


def score_prediction_residual(df: pd.DataFrame, res_bundle: Dict[str, Any]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute expected temperature, absolute residual, and anomaly flag."""
    expected = res_bundle["model"].predict(df.reindex(columns=res_bundle["features"]))
    actual = df["internal_temp_c"].to_numpy(dtype=float)
    residual = actual - expected
    abs_res = np.abs(residual)
    has_lag = df["temp_lag_10m"].notna().to_numpy()
    abs_res_clean = np.where(np.isnan(abs_res) | ~has_lag, 0.0, abs_res)
    flags = (abs_res_clean >= res_bundle["residual_threshold_c"]).astype(int)
    return abs_res_clean, flags, expected


def classify_physical_anomalies(
    observation: Dict[str, Any] | pd.Series, cfg: Dict[str, Any] | None = None
) -> Dict[str, Any]:
    """Identify specific anomaly types and data reliability using transparent physical rules."""
    cfg = cfg or load_config()
    a_cfg = cfg["anomaly_detection"]
    q_cfg = cfg["quality_and_anomalies"]

    anomaly_types: List[str] = []
    reasons: List[str] = []

    # 1. Monitoring Gap (timestamp & missingness rules; avoid treating delayed arrivals as gaps)
    if "s1_row_missing_flag" in observation and pd.notna(observation.get("s1_row_missing_flag")):
        s1_miss = bool(observation.get("s1_row_missing_flag"))
    else:
        s1_miss = bool(observation.get("s1_missing_flag", 0))
    s2_miss = bool(observation.get("s2_temp_missing_flag", 0) or observation.get("s2_row_missing_flag", False))
    s1_gap_time = observation.get("time_since_last_s1_reading_min", np.nan)
    s2_gap_time = observation.get("time_since_last_s2_reading_min", np.nan)
    s1_delay = observation.get("s1_arrival_delay_min", np.nan)
    gap_thresh = float(a_cfg["monitoring_gap_threshold_min"])
    delay_thresh = float(cfg["time"]["monitoring_gap_threshold_min"])

    gap_reasons = []
    if s1_miss and s2_miss:
        gap_reasons.append("Both S1 and S2 temperature readings unavailable")
    elif s1_miss:
        gap_reasons.append("S1 logistics reading missing at timestamp")
    elif s2_miss:
        gap_reasons.append("S2 carrier temperature reading missing")

    if pd.notna(s1_gap_time) and float(s1_gap_time) > gap_thresh:
        gap_reasons.append(f"S1 gap {float(s1_gap_time):.0f} min > {gap_thresh:.0f} min")
    if pd.notna(s2_gap_time) and float(s2_gap_time) > gap_thresh:
        gap_reasons.append(f"S2 gap {float(s2_gap_time):.0f} min > {gap_thresh:.0f} min")

    delayed_flag = (
        (pd.notna(s1_delay) and float(s1_delay) > delay_thresh)
        or (pd.notna(s1_gap_time) and float(s1_gap_time) > delay_thresh)
    )

    if gap_reasons:
        anomaly_types.append("monitoring_gap")
        reasons.extend(gap_reasons)

    if s1_miss and s2_miss:
        reliability = "unavailable"
    elif s1_miss or s2_miss or (pd.notna(s1_gap_time) and float(s1_gap_time) > gap_thresh):
        reliability = "degraded_single_source"
    elif delayed_flag:
        reliability = "delayed"
    else:
        reliability = "reliable"

    # 2. Sensor Anomaly (disagreement, spike, or drift — never blames a single sensor blindly)
    diff_avail = observation.get("s1_s2_abs_diff_avail_c", np.nan)
    jump_abs = observation.get("temp_jump_10m_abs", np.nan)
    trend_resid = observation.get("temp_trend_residual_30m", np.nan)

    if pd.notna(diff_avail) and float(diff_avail) > float(a_cfg["sensor_disagreement_threshold_c"]):
        anomaly_types.append("sensor_anomaly")
        reasons.append(
            f"Time-aligned S1/S2 disagreement of {float(diff_avail):.2f}°C (> {a_cfg['sensor_disagreement_threshold_c']}°C); inspect both sensors"
        )
    elif pd.notna(jump_abs) and float(jump_abs) > float(a_cfg["sensor_spike_jump_c"]):
        anomaly_types.append("sensor_anomaly")
        reasons.append(
            f"Sudden single-step temperature jump of {float(jump_abs):.2f}°C (residual={float(trend_resid) if pd.notna(trend_resid) else 0.0:.2f}°C)"
        )

    # 3. Equipment Risk (requires fault status OR high compressor + rising temp with closed doors)
    fault_flag = bool(observation.get("refrigeration_fault_flag", 0))
    comp_pct = observation.get("compressor_util_pct", np.nan)
    trend_30 = observation.get("temp_trend_30m_c_per_min", np.nan)
    door_open = observation.get("door_open", 0)
    door_freq = observation.get("door_open_freq_30m", 0.0)

    if fault_flag:
        anomaly_types.append("equipment_risk")
        reasons.append(f"Refrigeration/cooling Fault status reported (compressor={float(comp_pct) if pd.notna(comp_pct) else np.nan:.1f}%)")
    elif (
        pd.notna(comp_pct)
        and float(comp_pct) >= float(a_cfg["equipment_high_compressor_pct"])
        and pd.notna(trend_30)
        and float(trend_30) >= float(a_cfg["equipment_min_positive_trend_c_per_min"])
        and (pd.isna(door_open) or float(door_open) == 0.0)
        and (pd.isna(door_freq) or float(door_freq) == 0.0)
    ):
        anomaly_types.append("equipment_risk")
        reasons.append(
            f"Temperature rising ({float(trend_30):.4f}°C/min) with closed doors despite high compressor load ({float(comp_pct):.1f}%)"
        )

    # 4. Cooling Instability (oscillating/volatile detrended temp, NOT steady monotonic heating)
    detrended = observation.get("temp_detrended_fluctuation_30m", np.nan)
    roll_std = observation.get("rolling_temp_std_30m", np.nan)
    s1_stat = observation.get("s1_refrigeration_status")
    s2_stat = observation.get("s2_cooling_status")
    status_mismatch = (
        pd.notna(s1_stat) and pd.notna(s2_stat) and str(s1_stat) != str(s2_stat)
    )
    is_oscillation = (
        pd.notna(roll_std)
        and float(roll_std) >= float(a_cfg["cooling_instability_detrended_std_c"])
        and pd.notna(trend_resid)
        and abs(float(trend_resid)) >= float(a_cfg["cooling_instability_detrended_std_c"])
        and (pd.isna(jump_abs) or float(jump_abs) <= float(q_cfg["single_tick_spike_jump_c"]))
    )
    if status_mismatch or is_oscillation:
        anomaly_types.append("cooling_instability")
        if status_mismatch:
            reasons.append(f"Conflicting cooling states (S1={s1_stat}, S2={s2_stat})")
        else:
            reasons.append(
                f"Oscillating temperature variability (rolling_std={float(roll_std):.2f}°C, trend_residual={float(trend_resid):.2f}°C)"
            )

    return {
        "rule_anomaly_types": anomaly_types,
        "supporting_reasons": reasons,
        "data_reliability_status": reliability,
    }


def detect_anomalies(
    observation: Dict[str, Any] | pd.Series | pd.DataFrame,
    anomaly_bundle: Dict[str, Any],
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Reusable anomaly detection combining ML anomaly model + physical root-cause rules."""
    cfg = cfg or load_config()
    if isinstance(observation, pd.DataFrame):
        if len(observation) != 1:
            raise ValueError("detect_anomalies expects a single observation row.")
        obs_series = observation.iloc[0]
        obs_df = observation.copy()
    elif isinstance(observation, pd.Series):
        obs_series = observation
        obs_df = pd.DataFrame([observation.to_dict()])
    else:
        obs_series = pd.Series(observation)
        obs_df = pd.DataFrame([observation])

    # Score with selected anomaly model (IsolationForest or PredictionResidualRF)
    if anomaly_bundle["model_type"] == "IsolationForest":
        scores, ml_flags = score_isolation_forest(obs_df, anomaly_bundle)
        ml_score = float(scores[0])
        ml_flag = bool(ml_flags[0] == 1)
    else:
        scores, ml_flags, _ = score_prediction_residual(obs_df, anomaly_bundle)
        ml_score = float(scores[0])
        ml_flag = bool(ml_flags[0] == 1)

    rule_out = classify_physical_anomalies(obs_series, cfg)
    detected_types = list(rule_out["rule_anomaly_types"])
    reasons = list(rule_out["supporting_reasons"])

    # If Isolation Forest flags an anomaly but no physical rule matched, do not invent a root cause
    if ml_flag and len(detected_types) == 0:
        detected_types.append("unspecified_anomaly")
        reasons.append(
            f"Unsupervised {anomaly_bundle['model_type']} flagged multivariate deviation (score={ml_score:.3f}); requires manual inspection"
        )

    overall_flag = bool(ml_flag or len(rule_out["rule_anomaly_types"]) > 0)
    pred_ts = obs_series.get("prediction_time_utc", obs_series.get("ts_utc", pd.NaT))

    return {
        "anomaly_flag": overall_flag,
        "ml_anomaly_flag": ml_flag,
        "anomaly_score": round(ml_score, 4),
        "detected_anomaly_types": detected_types,
        "supporting_reasons": reasons,
        "data_reliability_status": rule_out["data_reliability_status"],
        "prediction_timestamp": pred_ts,
        "model_type": anomaly_bundle["model_type"],
    }


def save_anomaly_artifacts(
    anomaly_bundle: Dict[str, Any],
    cfg: Dict[str, Any] | None = None,
) -> Tuple[Path, Path]:
    """Save selected anomaly model and train-only preprocessing object."""
    cfg = cfg or load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"], cfg)
    models_dir.mkdir(parents=True, exist_ok=True)
    model_path = models_dir / "anomaly_model.joblib"
    preproc_path = models_dir / "preprocessing.joblib"
    joblib.dump(anomaly_bundle, model_path)
    joblib.dump(
        {
            "anomaly_preprocessor": anomaly_bundle.get("preprocessor"),
            "anomaly_features": anomaly_bundle.get("features"),
        },
        preproc_path,
    )
    return model_path, preproc_path


def load_anomaly_model(cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Load saved anomaly model bundle."""
    cfg = cfg or load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"], cfg)
    return joblib.load(models_dir / "anomaly_model.joblib")
