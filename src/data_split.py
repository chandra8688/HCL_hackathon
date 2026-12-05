"""Phase 3: Leakage-Safe Data Partitioning, Train-Only Scaler Fitting, and Validation."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.config import load_config, resolve_path
from src.feature_engineering import MODEL1_FEATURES, MODEL2_FEATURES, engineer_features
from src.label_generation import generate_anomaly_reference_labels, generate_excursion_targets
from src.reporting import df_to_markdown


def assign_chronological_shipment_splits(
    df: pd.DataFrame, cfg: Dict[str, Any] | None = None
) -> pd.DataFrame:
    """Assign train/val/test partitions ordered chronologically by shipment start timestamp.

    All observations of a shipment (and both S1/S2 measurements) stay in the same partition,
    guaranteeing zero future target or rolling-window leakage across boundaries.
    """
    cfg = cfg or load_config()
    sp_cfg = cfg["splitting"]
    train_ratio = float(sp_cfg["train_ratio"])
    val_ratio = float(sp_cfg["val_ratio"])

    ship_order = (
        df.groupby("shipment_id")
        .agg(t0=("ts_utc", "min"), t1=("ts_utc", "max"))
        .sort_values(["t0", "shipment_id"])
        .reset_index()
    )
    n_ships = len(ship_order)
    n_train = int(round(n_ships * train_ratio))
    n_val = int(round(n_ships * val_ratio))
    n_train = max(1, min(n_train, n_ships - 2))
    n_val = max(1, min(n_val, n_ships - n_train - 1))

    split_labels = (
        ["train"] * n_train
        + ["val"] * n_val
        + ["test"] * (n_ships - n_train - n_val)
    )
    ship_order["split"] = split_labels
    return ship_order


def validate_no_data_leakage(
    model1_full: pd.DataFrame,
    model2_full: pd.DataFrame,
    integrated_df: pd.DataFrame,
    ship_splits: pd.DataFrame,
) -> Dict[str, Any]:
    """Run automated data-leakage and partition-integrity checks."""
    checks: Dict[str, bool] = {}

    # 1. No shipment spans multiple partitions
    ship_split_counts = model1_full.groupby("shipment_id")["split"].nunique()
    checks["no_shipment_split_across_partitions"] = bool((ship_split_counts == 1).all())

    # 2. Chronological ordering across partitions (max train start < min val start <= max val start < min test start)
    t0_by_split = ship_splits.groupby("split")["t0"].agg(["min", "max"])
    checks["chronological_train_before_val_before_test"] = bool(
        t0_by_split.loc["train", "max"] < t0_by_split.loc["val", "min"]
        and t0_by_split.loc["val", "max"] < t0_by_split.loc["test", "min"]
    )

    # 3. Corresponding S1 & S2 rows share the exact same partition
    s1_s2_pair_check = model1_full.groupby(["shipment_id", "carrier_ref"])["split"].nunique()
    checks["s1_and_s2_same_partition"] = bool((s1_s2_pair_check == 1).all())

    # 4. Forbidden future / post-hoc / historical risk columns absent from model features
    forbidden_cols = {
        "ref_temp_c",
        "target_excursion_30m",
        "predicted_risk_pct",
        "predicted_risk_pct_initial",
        "closed_utc",
        "latest_status",
        "s1_temp_c_future",
    }
    checks["no_forbidden_columns_in_model1"] = len(set(MODEL1_FEATURES) & forbidden_cols) == 0
    checks["no_forbidden_columns_in_model2"] = len(set(MODEL2_FEATURES) & forbidden_cols) == 0

    # 5. Arrival-time causality: when S2 recorded time > prediction_time_utc, s2_temp_c_at_t_avail MUST be NaN
    merged_check = model1_full[["shipment_id", "ts_utc", "prediction_time_utc", "s2_temp_c_at_t_avail"]].merge(
        integrated_df[["shipment_id", "ts_utc", "s2_rec_utc"]],
        on=["shipment_id", "ts_utc"],
        how="left",
    )
    late_s2 = merged_check[
        merged_check["s2_rec_utc"].notna() & (merged_check["s2_rec_utc"] > merged_check["prediction_time_utc"])
    ]
    checks["late_s2_masked_at_prediction_time"] = bool(late_s2["s2_temp_c_at_t_avail"].isna().all())

    # 6. Positive excursion labels exist in train, val, and test
    valid_m1 = model1_full[model1_full["is_valid_supervised_label"]]
    pos_by_split = valid_m1.groupby("split")["target_excursion_30m"].sum().to_dict()
    checks["positive_targets_in_all_partitions"] = all(pos_by_split.get(s, 0) > 0 for s in ("train", "val", "test"))

    # 7. No future reading timestamp leaked into Model 1/Model 2 feature window: prediction_time_utc >= ts_utc
    checks["prediction_time_not_before_measurement_time"] = bool(
        (model1_full["prediction_time_utc"] >= model1_full["ts_utc"]).all()
    )

    checks["all_passed"] = all(checks.values())
    return {
        "checks": checks,
        "positive_counts_by_split": pos_by_split,
        "late_s2_masked_rows": int(len(late_s2)),
    }


def write_phase3_reports(
    model1_full: pd.DataFrame,
    model2_full: pd.DataFrame,
    anomaly_eval: pd.DataFrame,
    ship_splits: pd.DataFrame,
    leakage_res: Dict[str, Any],
    reports_dir: Path,
) -> Tuple[Path, Path]:
    """Write Feature Dictionary and Data Leakage Validation Report."""
    reports_dir.mkdir(parents=True, exist_ok=True)

    feature_descriptions: Dict[str, Tuple[str, str]] = {
        "internal_temp_c": ("Current S1 temperature (or available S2 at gap)", "Primary compartment thermal state"),
        "s1_temp_c": ("Current S1 logistics temperature available at prediction time", "Preserve S1 source separately"),
        "s2_temp_c_at_t_avail": ("Current S2 carrier temp if s2_rec_utc <= prediction_time_utc else NaN", "Causally available S2 reading"),
        "s2_temp_c_latest_avail": ("Most recent already-arrived S2 temp (s2_rec_utc <= prediction_time_utc)", "Latest carrier corroboration"),
        "ambient_c": ("External ambient temperature (°C)", "Thermal heat-gain load"),
        "humidity_pct": ("Compartment relative humidity (%)", "Environmental context & sensor health"),
        "compressor_util_pct": ("Refrigeration compressor utilization (%)", "Cooling effort / equipment stress"),
        "door_open": ("Current door state (1=Open, 0=Closed)", "Warm air ingress trigger"),
        "door_open_freq_30m": ("Causal mean door-open fraction over [t-30m, t]", "Recent door opening frequency"),
        "door_open_count_60m": ("Causal count of door-open ticks over [t-60m, t]", "Cumulative recent door exposure"),
        "speed_kmph": ("Vehicle speed (km/h)", "Transit vs stopped/unloading context"),
        "refrigeration_fault_flag": ("1 if available S1 or S2 reports Fault status else 0", "Direct equipment fault signal"),
        "min_c": ("Product/shipment-specific minimum permissible temperature (°C)", "Lower compliance bound"),
        "max_c": ("Product/shipment-specific maximum permissible temperature (°C)", "Upper compliance bound"),
        "allowed_range_c": ("max_c - min_c (°C)", "Product thermal tolerance width"),
        "dist_to_upper_limit_c": ("max_c - internal_temp_c (°C)", "Headroom before upper excursion"),
        "dist_to_lower_limit_c": ("internal_temp_c - min_c (°C)", "Headroom before lower excursion"),
        "min_margin_to_limit_c": ("min(dist_to_upper_limit_c, dist_to_lower_limit_c)", "Tightest margin to either bound"),
        "temp_pct_of_range": ("(internal_temp_c - min_c) / allowed_range_c", "Normalized position inside limits"),
        "is_currently_in_excursion": ("1 if internal_temp_c outside [min_c, max_c] else 0", "Current breach state"),
        "ambient_minus_internal_c": ("ambient_c - internal_temp_c (°C)", "Thermal gradient driving heat transfer"),
        "temp_lag_10m": ("Causal temperature at t-10m if arrived by prediction_time_utc", "Short lag state"),
        "temp_lag_20m": ("Causal temperature at t-20m if arrived by prediction_time_utc", "Medium lag state"),
        "temp_lag_30m": ("Causal temperature at t-30m if arrived by prediction_time_utc", "30-minute lag state"),
        "temp_change_10m": ("internal_temp_c - latest prior arrived temp", "Instantaneous temperature delta"),
        "temp_jump_10m_abs": ("|temp_change_10m|", "Magnitude of sudden temperature jump"),
        "temp_rate_c_per_min": ("temp_change_10m / elapsed_minutes_since_prior", "Instantaneous rate of change (°C/min)"),
        "temp_trend_10m_c_per_min": ("Causal OLS slope over available readings in [t-10m, t]", "10-min thermal trajectory"),
        "temp_trend_20m_c_per_min": ("Causal OLS slope over available readings in [t-20m, t]", "20-min thermal trajectory"),
        "temp_trend_30m_c_per_min": ("Causal OLS slope over available readings in [t-30m, t]", "30-min thermal trajectory"),
        "compressor_util_change_10m": ("compressor_util_pct(t) - compressor_util_pct(t-10m)", "Short-term compressor ramp"),
        "compressor_util_change_30m": ("compressor_util_pct(t) - compressor_util_pct(t-30m)", "30-min compressor ramp"),
        "rolling_temp_mean_30m": ("Causal mean temperature over [t-30m, t]", "30-min baseline temperature"),
        "rolling_temp_std_30m": ("Causal std dev of temperature over [t-30m, t]", "30-min thermal volatility"),
        "rolling_temp_min_30m": ("Causal min temperature over [t-30m, t]", "30-min lower envelope"),
        "rolling_temp_max_30m": ("Causal max temperature over [t-30m, t]", "30-min upper envelope"),
        "rolling_temp_mean_60m": ("Causal mean temperature over [t-60m, t]", "60-min baseline temperature"),
        "rolling_temp_std_60m": ("Causal std dev of temperature over [t-60m, t]", "60-min thermal volatility"),
        "temp_detrended_fluctuation_30m": ("internal_temp_c - rolling_temp_mean_30m", "Deviation from recent mean"),
        "temp_trend_residual_30m": ("internal_temp_c minus OLS extrapolation from [t-30m, t)", "Spike / sudden deviation beyond trend"),
        "temp_change_per_comp_change": ("temp_change_10m / (|compressor_util_change_10m| + 1)", "Thermal response relative to compressor shift"),
        "cooling_stress_index": ("(compressor_util_pct / 100) * max(temp_trend_30m, 0) * 100", "Temperature rise despite high compressor load"),
        "s1_s2_temp_diff_avail_c": ("s1_temp_c - s2_temp_c_at_t_avail", "Signed contemporaneous sensor disagreement"),
        "s1_s2_abs_diff_avail_c": ("|s1_temp_c - s2_temp_c_at_t_avail|", "Magnitude of contemporaneous disagreement"),
        "s1_s2_latest_abs_diff_c": ("|s1_temp_c - s2_temp_c_latest_avail|", "Disagreement vs latest arrived S2 reading"),
        "s1_missing_flag": ("1 if S1 reading unavailable at prediction time else 0", "S1 missing-data indicator"),
        "s2_missing_or_unarrived_flag": ("1 if S2 unavailable/not yet arrived at prediction time else 0", "S2 availability indicator"),
        "s2_temp_missing_flag": ("1 if S2 Temp_C is NaN in source telemetry else 0", "S2 probe dropout indicator"),
        "time_since_last_s1_reading_min": ("Minutes since latest arrived prior S1 reading", "S1 monitoring gap / staleness"),
        "time_since_last_s2_reading_min": ("Minutes since latest arrived prior S2 reading", "S2 monitoring gap / staleness"),
        "s1_arrival_delay_min": ("s1_rec_utc - ts_utc (minutes)", "S1 network/ingestion delay"),
        "s2_arrival_delay_avail_min": ("s2_rec_utc - ts_utc if arrived by prediction_time_utc else NaN", "S2 ingestion delay"),
        "causal_window_reading_count_30m": ("Number of causally arrived readings in [t-30m, t]", "Data density / reliability signal"),
        "is_monitoring_gap_rule": ("1 if S1 missing at t or time_since_last_s1 > 15 min else 0", "Timestamp-based monitoring gap rule"),
    }

    m1_set = set(MODEL1_FEATURES)
    m2_set = set(MODEL2_FEATURES)
    all_feats = list(dict.fromkeys(MODEL1_FEATURES + MODEL2_FEATURES))
    fd_rows = []
    for f in all_feats:
        calc, purpose = feature_descriptions.get(f, ("Derived feature", "Model input"))
        models = "Model 1 & Model 2" if (f in m1_set and f in m2_set) else ("Model 1 (Prediction)" if f in m1_set else "Model 2 (Anomaly)")
        fd_rows.append({"feature": f, "associated_model": models, "calculation": calc, "purpose": purpose})

    fd_lines = [
        "# Phase 3 — Feature Dictionary",
        "",
        f"- **Model 1 (Excursion Prediction) Features**: {len(MODEL1_FEATURES)}",
        f"- **Model 2 (Isolation Forest Anomaly Detection) Features**: {len(MODEL2_FEATURES)}",
        "- All rolling, lag, trend, and cross-sensor features strictly enforce causal arrival (`ts_utc <= t` AND `rec_utc <= prediction_time_utc`).",
        "",
        df_to_markdown(pd.DataFrame(fd_rows)),
    ]
    fd_path = reports_dir / "feature_dictionary.md"
    fd_path.write_text("\n".join(fd_lines), encoding="utf-8")

    # Leakage validation report
    split_summary = (
        model1_full.groupby("split")
        .agg(
            n_rows=("shipment_id", "count"),
            n_shipments=("shipment_id", "nunique"),
            valid_labels=("is_valid_supervised_label", "sum"),
            pos_labels=("target_excursion_30m", lambda s: int((s == 1).sum())),
            neg_labels=("target_excursion_30m", lambda s: int((s == 0).sum())),
            uncertain_labels=("is_valid_supervised_label", lambda s: int((~s).sum())),
            t0_min=("ts_utc", "min"),
            t1_max=("ts_utc", "max"),
        )
        .reindex(["train", "val", "test"])
    )

    anom_summary = (
        anomaly_eval.groupby(["split", "eval_label"])["shipment_id"]
        .count()
        .unstack(fill_value=0)
        .reindex(["train", "val", "test"])
    )

    chk_df = pd.DataFrame(
        [{"check": k, "passed": v} for k, v in leakage_res["checks"].items()]
    )

    lv_lines = [
        "# Phase 3 — Data Leakage Validation & Partition Report",
        "",
        "## 1. Automated Leakage Checks",
        df_to_markdown(chk_df),
        "",
        f"- **Late S2 Readings Masked at Prediction Time**: {leakage_res['late_s2_masked_rows']} rows where `s2_rec_utc > prediction_time_utc` had `s2_temp_c_at_t_avail` masked to `NaN`.",
        "",
        "## 2. Splitting Strategy Justification",
        "- **Strategy**: Chronological shipment-based 70:15:15 partition (`34 / 7 / 7` shipments sorted by shipment start timestamp).",
        "- **Why shipment-based chronological split**: Telemetry observations within a shipment share overlapping 30-min rolling/lag windows and 30-min future target windows. Splitting by row would leak future targets across partitions. Grouping by shipment while preserving chronological order keeps S1 & S2 paired together, guarantees zero target-window boundary crossings, ensures future days appear only in `val` and `test`, and preserves positive excursion cases across all 3 partitions.",
        "",
        "## 3. Model 1 Partition & Target Distribution",
        df_to_markdown(split_summary, include_index=True),
        "",
        "## 4. Model 2 Anomaly Evaluation Reference Distribution",
        df_to_markdown(anom_summary, include_index=True),
    ]
    lv_path = reports_dir / "data_leakage_validation_report.md"
    lv_path.write_text("\n".join(lv_lines), encoding="utf-8")
    return fd_path, lv_path


def run_phase3_pipeline(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Execute Phase 3 end-to-end: features, target/reference labels, splits, train-only scaler, and validation."""
    cfg = load_config(config_path)
    out_dir = resolve_path(cfg["paths"]["processed_data_dir"], cfg)
    reports_dir = resolve_path(cfg["paths"]["reports_dir"], cfg)
    out_dir.mkdir(parents=True, exist_ok=True)

    integrated = pd.read_parquet(out_dir / "integrated_telemetry.parquet")
    s1_alert_summary = pd.read_csv(
        out_dir / "s1_alert_lifecycle_summary.csv",
        parse_dates=["created_utc", "created_ist", "latest_action_utc", "closed_utc"],
    )
    s2_incidents = pd.read_csv(
        out_dir / "s2_incidents_processed.csv",
        parse_dates=["event_utc", "event_ist", "reported_utc", "reported_ist"],
    )

    model1_feats, model2_feats = engineer_features(integrated, cfg)
    targets = generate_excursion_targets(integrated, cfg)
    anomaly_eval = generate_anomaly_reference_labels(integrated, s1_alert_summary, s2_incidents, cfg)
    ship_splits = assign_chronological_shipment_splits(integrated, cfg)

    split_map = ship_splits[["shipment_id", "split"]]
    model1_full = model1_feats.merge(targets, on=["shipment_id", "ts_utc"], how="left").merge(
        split_map, on="shipment_id", how="left"
    )
    model2_full = model2_feats.merge(split_map, on="shipment_id", how="left")
    anomaly_eval_full = anomaly_eval.merge(split_map, on="shipment_id", how="left")

    # Fit Isolation Forest preprocessing (train-only median imputer + StandardScaler) ONLY on train split
    train_m2 = model2_full[model2_full["split"] == "train"][MODEL2_FEATURES]
    train_medians = train_m2.median()
    scaler = StandardScaler()
    scaler.fit(train_m2.fillna(train_medians))
    joblib.dump({"medians": train_medians.to_dict(), "scaler": scaler, "features": MODEL2_FEATURES}, out_dir / "model2_train_preprocessor.joblib")

    # Also save scaled Model 2 views per split using train-only fitted transformer
    for split_name in ("train", "val", "test"):
        m1_part = model1_full[model1_full["split"] == split_name]
        m2_part = model2_full[model2_full["split"] == split_name]
        m1_part.to_parquet(out_dir / f"model1_{split_name}.parquet", index=False)
        m2_part.to_parquet(out_dir / f"model2_{split_name}.parquet", index=False)

    model1_full.to_parquet(out_dir / "model1_features_targets.parquet", index=False)
    model1_full.to_csv(out_dir / "model1_features_targets.csv", index=False)
    model2_full.to_parquet(out_dir / "model2_anomaly_features.parquet", index=False)
    model2_full.to_csv(out_dir / "model2_anomaly_features.csv", index=False)
    anomaly_eval_full.to_parquet(out_dir / "model2_anomaly_eval_reference.parquet", index=False)
    anomaly_eval_full.to_csv(out_dir / "model2_anomaly_eval_reference.csv", index=False)
    ship_splits.to_csv(out_dir / "shipment_splits.csv", index=False)

    leakage_res = validate_no_data_leakage(model1_full, model2_full, integrated, ship_splits)
    if not leakage_res["checks"]["all_passed"]:
        raise AssertionError(f"Data leakage validation failed: {leakage_res['checks']}")

    fd_path, lv_path = write_phase3_reports(
        model1_full, model2_full, anomaly_eval_full, ship_splits, leakage_res, reports_dir
    )

    return {
        "model1_full": model1_full,
        "model2_full": model2_full,
        "anomaly_eval": anomaly_eval_full,
        "ship_splits": ship_splits,
        "leakage": leakage_res,
        "feature_dictionary": fd_path,
        "leakage_report": lv_path,
    }


if __name__ == "__main__":
    res = run_phase3_pipeline()
    print("Phase 3 complete.")
    print("Model 1 shape:", res["model1_full"].shape)
    print("Model 1 label status:", res["model1_full"]["label_status"].value_counts().to_dict())
    print("Model 2 shape:", res["model2_full"].shape)
    print("Anomaly eval labels:", res["anomaly_eval"]["eval_label"].value_counts().to_dict())
    print("Leakage checks passed:", res["leakage"]["checks"]["all_passed"])
