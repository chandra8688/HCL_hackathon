"""Phase 6: Comprehensive Predictive & Anomaly Evaluation, Calibration, Selection, and Freezing."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import pandas as pd
from src.prediction import (
    get_positive_class_probabilities,
    load_predictive_splits,
    predict_temperature_trend_baseline,
    save_predictive_model,
    train_and_tune_candidates,
)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV, calibration_curve
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GroupKFold

from src.anomaly_detection import (
    MODEL2_CONTEXT_FEATURES,
    detect_anomalies,
    fit_isolation_forest_candidate,
    fit_prediction_residual_model,
    fit_statistical_baseline,
    load_anomaly_splits,
    save_anomaly_artifacts,
    score_isolation_forest,
    score_prediction_residual,
    score_statistical_baseline,
)
from src.config import load_config, resolve_path
from src.explainability import generate_shap_plots
from src.feature_engineering import MODEL1_FEATURES
from src.reporting import df_to_markdown


def compute_classification_metrics(
    y_true: np.ndarray, probs: np.ndarray, threshold: float = 0.50
) -> Dict[str, Any]:
    """Compute standard binary classification metrics and confusion matrix components."""
    preds = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, preds, labels=[0, 1]).ravel()
    fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
    fnr = float(fn / (fn + tp)) if (fn + tp) > 0 else 0.0
    return {
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, probs)), 4) if len(np.unique(y_true)) > 1 else np.nan,
        "pr_auc": round(float(average_precision_score(y_true, probs)), 4) if len(np.unique(y_true)) > 1 else np.nan,
        "brier": round(float(brier_score_loss(y_true, probs)), 4),
        "fpr": round(fpr, 4),
        "fnr": round(fnr, 4),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }


def evaluate_incident_level_lead_times(
    df_split: pd.DataFrame, probs: np.ndarray, threshold: float = 0.50, horizon_min: float = 30.0
) -> Dict[str, Any]:
    """Evaluate episode-level advance warnings and lead times using actual prediction_time_utc.

    Strictly requires prediction_time_utc < actual_excursion_start_time, and separates
    within-horizon warnings (0 < lead_time <= 30m) from extended early warnings (> 30m).
    """
    work = df_split.copy()
    work["prob"] = probs
    work["pred"] = (probs >= threshold).astype(int)
    pred_col = "prediction_time_utc" if "prediction_time_utc" in work.columns else "ts_utc"

    n_actual_episodes = 0
    n_predicted_in_horizon = 0
    n_extended_early = 0
    n_missed = 0
    n_false_episodes = 0
    horizon_lead_times: List[float] = []
    all_advance_lead_times: List[float] = []
    episode_rows: List[Dict[str, Any]] = []

    for sh, grp in work.groupby("shipment_id", sort=True):
        grp = grp.sort_values(pred_col).reset_index(drop=True)
        if "ref_temp_c" in grp.columns:
            exc_mask = grp["ref_temp_c"].notna() & ((grp["ref_temp_c"] > grp["max_c"]) | (grp["ref_temp_c"] < grp["min_c"]))
        else:
            exc_mask = grp["is_currently_in_excursion"] == 1
        if exc_mask.any():
            n_actual_episodes += 1
            actual_start_ts = grp.loc[exc_mask, "ts_utc"].min()
            pre_warnings = grp[(grp[pred_col] < actual_start_ts) & (grp["pred"] == 1)]
            in_horizon_warnings = pre_warnings[
                (actual_start_ts - pre_warnings[pred_col]).dt.total_seconds() / 60.0 <= horizon_min
            ]
            if len(in_horizon_warnings) > 0:
                first_h_ts = in_horizon_warnings[pred_col].iloc[0]
                lead_h = float((actual_start_ts - first_h_ts).total_seconds() / 60.0)
                n_predicted_in_horizon += 1
                horizon_lead_times.append(lead_h)
                first_any_ts = pre_warnings[pred_col].iloc[0]
                lead_any = float((actual_start_ts - first_any_ts).total_seconds() / 60.0)
                all_advance_lead_times.append(lead_any)
                if lead_any > horizon_min:
                    n_extended_early += 1
                status = "predicted_within_30m_horizon"
                first_warn_ts, lead_min = first_h_ts, lead_h
            elif len(pre_warnings) > 0:
                first_warn_ts = pre_warnings[pred_col].iloc[0]
                lead_min = float((actual_start_ts - first_warn_ts).total_seconds() / 60.0)
                n_extended_early += 1
                all_advance_lead_times.append(lead_min)
                status = "extended_early_warning_gt_30m"
            else:
                first_warn_ts = pd.NaT
                lead_min = np.nan
                n_missed += 1
                status = "missed_advance_warning"
            episode_rows.append(
                {
                    "shipment_id": sh,
                    "episode_type": "excursion",
                    "actual_excursion_ts": actual_start_ts,
                    "first_warning_pred_time": first_warn_ts,
                    "lead_time_min": round(lead_min, 2) if pd.notna(lead_min) else np.nan,
                    "outcome": status,
                }
            )
        else:
            false_warns = grp[grp["pred"] == 1]
            if len(false_warns) > 0:
                n_false_episodes += 1
                episode_rows.append(
                    {
                        "shipment_id": sh,
                        "episode_type": "normal",
                        "actual_excursion_ts": pd.NaT,
                        "first_warning_pred_time": false_warns[pred_col].iloc[0],
                        "lead_time_min": np.nan,
                        "outcome": "false_warning_episode",
                    }
                )

    return {
        "actual_excursion_episodes": n_actual_episodes,
        "predicted_episodes_within_30m": n_predicted_in_horizon,
        "extended_early_warning_episodes": n_extended_early,
        "missed_episodes": n_missed,
        "false_warning_episodes": n_false_episodes,
        "mean_lead_time_min": round(float(np.mean(horizon_lead_times)), 2) if horizon_lead_times else np.nan,
        "min_lead_time_min": round(float(np.min(horizon_lead_times)), 2) if horizon_lead_times else np.nan,
        "max_lead_time_min": round(float(np.max(horizon_lead_times)), 2) if horizon_lead_times else np.nan,
        "episode_details": pd.DataFrame(episode_rows),
    }


def evaluate_synthetic_anomaly_scenarios(
    anomaly_bundle: Dict[str, Any], cfg: Dict[str, Any]
) -> pd.DataFrame:
    """Test anomaly detection + physical rules on 6 controlled synthetic scenarios (separate from real eval)."""
    scenarios = [
        (
            "1_Sudden_Sensor_Spike",
            {
                "internal_temp_c": 28.5, "temp_jump_10m_abs": 23.3, "temp_rate_c_per_min": 2.33,
                "rolling_temp_std_30m": 11.6, "rolling_temp_std_60m": 8.9, "temp_detrended_fluctuation_30m": 17.4,
                "temp_trend_residual_30m": 23.2, "s1_s2_abs_diff_avail_c": 23.4, "s1_s2_latest_abs_diff_c": 23.4,
                "compressor_util_pct": 48.0, "compressor_util_change_10m": 0.5, "compressor_util_change_30m": 1.0,
                "temp_change_per_comp_change": 15.0, "cooling_stress_index": 35.0, "door_open": 0.0,
                "door_open_freq_30m": 0.0, "ambient_c": 32.0, "ambient_minus_internal_c": 3.5, "humidity_pct": 52.0,
                "refrigeration_fault_flag": 0.0, "time_since_last_s1_reading_min": 10.0,
                "time_since_last_s2_reading_min": 10.0, "is_monitoring_gap_rule": 0.0,
                "s1_missing_flag": 0.0, "s2_temp_missing_flag": 0.0, "s1_arrival_delay_min": 1.0,
                "temp_pct_of_range": 4.4, "min_margin_to_limit_c": -20.5, "temp_trend_30m_c_per_min": 0.77,
            },
        ),
        (
            "2_Persistent_Sensor_Offset",
            {
                "internal_temp_c": 5.2, "temp_jump_10m_abs": 0.1, "temp_rate_c_per_min": 0.01,
                "rolling_temp_std_30m": 0.12, "rolling_temp_std_60m": 0.14, "temp_detrended_fluctuation_30m": 0.05,
                "temp_trend_residual_30m": 0.05, "s1_s2_abs_diff_avail_c": 2.2, "s1_s2_latest_abs_diff_c": 2.2,
                "compressor_util_pct": 47.0, "compressor_util_change_10m": 0.2, "compressor_util_change_30m": -0.5,
                "temp_change_per_comp_change": 0.08, "cooling_stress_index": 0.2, "door_open": 0.0,
                "door_open_freq_30m": 0.0, "ambient_c": 33.0, "ambient_minus_internal_c": 27.8, "humidity_pct": 51.0,
                "refrigeration_fault_flag": 0.0, "time_since_last_s1_reading_min": 10.0,
                "time_since_last_s2_reading_min": 10.0, "is_monitoring_gap_rule": 0.0,
                "s1_missing_flag": 0.0, "s2_temp_missing_flag": 0.0, "s1_arrival_delay_min": 1.0,
                "temp_pct_of_range": 0.53, "min_margin_to_limit_c": 2.8, "temp_trend_30m_c_per_min": 0.002,
            },
        ),
        (
            "3_Rising_Temp_High_Compressor",
            {
                "internal_temp_c": 7.1, "temp_jump_10m_abs": 0.7, "temp_rate_c_per_min": 0.07,
                "rolling_temp_std_30m": 0.9, "rolling_temp_std_60m": 1.1, "temp_detrended_fluctuation_30m": 0.85,
                "temp_trend_residual_30m": 0.15, "s1_s2_abs_diff_avail_c": 0.1, "s1_s2_latest_abs_diff_c": 0.1,
                "compressor_util_pct": 95.0, "compressor_util_change_10m": 6.0, "compressor_util_change_30m": 20.0,
                "temp_change_per_comp_change": 0.10, "cooling_stress_index": 6.2, "door_open": 0.0,
                "door_open_freq_30m": 0.0, "ambient_c": 35.0, "ambient_minus_internal_c": 27.9, "humidity_pct": 54.0,
                "refrigeration_fault_flag": 1.0, "time_since_last_s1_reading_min": 10.0,
                "time_since_last_s2_reading_min": 10.0, "is_monitoring_gap_rule": 0.0,
                "s1_missing_flag": 0.0, "s2_temp_missing_flag": 0.0, "s1_arrival_delay_min": 1.0,
                "temp_pct_of_range": 0.85, "min_margin_to_limit_c": 0.9, "temp_trend_30m_c_per_min": 0.065,
            },
        ),
        (
            "4_Cooling_Oscillations",
            {
                "internal_temp_c": 6.2, "temp_jump_10m_abs": 1.4, "temp_rate_c_per_min": 0.14,
                "rolling_temp_std_30m": 0.75, "rolling_temp_std_60m": 0.65, "temp_detrended_fluctuation_30m": 0.9,
                "temp_trend_residual_30m": 1.1, "s1_s2_abs_diff_avail_c": 0.15, "s1_s2_latest_abs_diff_c": 0.15,
                "compressor_util_pct": 72.0, "compressor_util_change_10m": -15.0, "compressor_util_change_30m": 12.0,
                "temp_change_per_comp_change": 0.09, "cooling_stress_index": 0.8, "door_open": 0.0,
                "door_open_freq_30m": 0.0, "ambient_c": 32.0, "ambient_minus_internal_c": 25.8, "humidity_pct": 53.0,
                "refrigeration_fault_flag": 0.0, "time_since_last_s1_reading_min": 10.0,
                "time_since_last_s2_reading_min": 10.0, "is_monitoring_gap_rule": 0.0,
                "s1_missing_flag": 0.0, "s2_temp_missing_flag": 0.0, "s1_arrival_delay_min": 1.0,
                "temp_pct_of_range": 0.70, "min_margin_to_limit_c": 1.8, "temp_trend_30m_c_per_min": 0.01,
            },
        ),
        (
            "5_Missing_Sensor_Readings",
            {
                "internal_temp_c": np.nan, "temp_jump_10m_abs": np.nan, "temp_rate_c_per_min": np.nan,
                "rolling_temp_std_30m": 0.1, "rolling_temp_std_60m": 0.12, "temp_detrended_fluctuation_30m": np.nan,
                "temp_trend_residual_30m": np.nan, "s1_s2_abs_diff_avail_c": np.nan, "s1_s2_latest_abs_diff_c": np.nan,
                "compressor_util_pct": np.nan, "compressor_util_change_10m": np.nan, "compressor_util_change_30m": np.nan,
                "temp_change_per_comp_change": np.nan, "cooling_stress_index": np.nan, "door_open": np.nan,
                "door_open_freq_30m": 0.0, "ambient_c": np.nan, "ambient_minus_internal_c": np.nan, "humidity_pct": np.nan,
                "refrigeration_fault_flag": 0.0, "time_since_last_s1_reading_min": 40.0,
                "time_since_last_s2_reading_min": 10.0, "is_monitoring_gap_rule": 1.0,
                "s1_missing_flag": 1.0, "s2_temp_missing_flag": 1.0, "s1_arrival_delay_min": np.nan,
                "temp_pct_of_range": np.nan, "min_margin_to_limit_c": np.nan, "temp_trend_30m_c_per_min": np.nan,
            },
        ),
        (
            "6_Normal_Refrigeration",
            {
                "internal_temp_c": 5.05, "temp_jump_10m_abs": 0.08, "temp_rate_c_per_min": 0.008,
                "rolling_temp_std_30m": 0.11, "rolling_temp_std_60m": 0.12, "temp_detrended_fluctuation_30m": 0.04,
                "temp_trend_residual_30m": 0.03, "s1_s2_abs_diff_avail_c": 0.09, "s1_s2_latest_abs_diff_c": 0.09,
                "compressor_util_pct": 48.0, "compressor_util_change_10m": 0.5, "compressor_util_change_30m": 1.0,
                "temp_change_per_comp_change": 0.05, "cooling_stress_index": 0.1, "door_open": 0.0,
                "door_open_freq_30m": 0.0, "ambient_c": 33.0, "ambient_minus_internal_c": 27.95, "humidity_pct": 52.0,
                "refrigeration_fault_flag": 0.0, "time_since_last_s1_reading_min": 10.0,
                "time_since_last_s2_reading_min": 10.0, "is_monitoring_gap_rule": 0.0,
                "s1_missing_flag": 0.0, "s2_temp_missing_flag": 0.0, "s1_arrival_delay_min": 1.0,
                "temp_pct_of_range": 0.51, "min_margin_to_limit_c": 2.95, "temp_trend_30m_c_per_min": 0.002,
            },
        ),
    ]
    out_rows = []
    for name, obs in scenarios:
        res = detect_anomalies(obs, anomaly_bundle, cfg)
        out_rows.append(
            {
                "scenario": name,
                "anomaly_flag": res["anomaly_flag"],
                "ml_anomaly_flag": res["ml_anomaly_flag"],
                "anomaly_score": res["anomaly_score"],
                "detected_anomaly_types": ", ".join(res["detected_anomaly_types"]) or "none",
                "data_reliability_status": res["data_reliability_status"],
            }
        )
    return pd.DataFrame(out_rows)


def run_phase6_evaluation(cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Execute full Phase 6 evaluation, calibration check, threshold selection, SHAP, test eval, and model saving."""
    cfg = cfg or load_config()
    reports_dir = resolve_path(cfg["paths"]["reports_dir"], cfg)
    figures_dir = resolve_path(cfg["paths"]["figures_dir"], cfg)
    models_dir = resolve_path(cfg["paths"]["models_dir"], cfg)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    # --- 1. Predictive Model Evaluation on Validation ---
    sp = load_predictive_splits(cfg)
    cand_res = train_and_tune_candidates(
        sp["X_train"], sp["y_train"], sp["X_val"], sp["y_val"], sp["meta_val"], cfg
    )

    val_comp_rows: List[Dict[str, Any]] = []
    val_probs_by_family: Dict[str, np.ndarray] = {}
    in_range_val = (sp["X_val"]["is_currently_in_excursion"] == 0).to_numpy()

    for row in cand_res["best_per_family"].itertuples(index=False):
        cid = row.candidate_id
        fam = row.model_family
        if fam == "TemperatureTrendBaseline":
            probs, _ = predict_temperature_trend_baseline(sp["X_val"], cfg["prediction"]["horizon_minutes"])
        else:
            probs = get_positive_class_probabilities(cand_res["trained_models"][cid], sp["X_val"])
        val_probs_by_family[fam] = probs

        obs_m = compute_classification_metrics(sp["y_val"], probs, threshold=0.50)
        prev_m = compute_classification_metrics(sp["y_val"][in_range_val], probs[in_range_val], threshold=0.50)
        inc_m = evaluate_incident_level_lead_times(sp["df_val"], probs, threshold=0.50)

        val_comp_rows.append(
            {
                "candidate_id": cid,
                "model_family": fam,
                "weighting": row.weighting,
                **obs_m,
                "preventive_pr_auc": prev_m["pr_auc"],
                "preventive_recall_at_50": prev_m["recall"],
                "episodes_predicted_within_30m": inc_m["predicted_episodes_within_30m"],
                "episodes_total": inc_m["actual_excursion_episodes"],
                "false_warning_episodes": inc_m["false_warning_episodes"],
                "mean_lead_time_min": inc_m["mean_lead_time_min"],
            }
        )

    val_comp_df = pd.DataFrame(val_comp_rows).sort_values(
        ["pr_auc", "preventive_pr_auc", "brier"], ascending=[False, False, True]
    ).reset_index(drop=True)
    val_comp_df.to_csv(reports_dir / "model_comparison.csv", index=False)

    # Select best ML model family on validation (exclude simple baseline for primary ML pick)
    ml_only = val_comp_df[val_comp_df["model_family"] != "TemperatureTrendBaseline"]
    best_row = ml_only.iloc[0]
    selected_cid = best_row["candidate_id"]
    selected_model = cand_res["trained_models"][selected_cid]
    raw_val_probs = val_probs_by_family[best_row["model_family"]]

    # --- 2. Grouped Sigmoid Calibration Check (fit ONLY on train grouped by shipment_id) ---
    gkf = GroupKFold(n_splits=5)
    train_groups = sp["meta_train"]["shipment_id"].to_numpy()
    # Fit calibrated version on train-only grouped CV folds
    cal_model = CalibratedClassifierCV(
        estimator=clone(selected_model), method="sigmoid", cv=gkf.split(sp["X_train"], sp["y_train"], train_groups)
    )
    cal_model.fit(sp["X_train"], sp["y_train"])
    cal_val_probs = cal_model.predict_proba(sp["X_val"])[:, 1]
    raw_brier = float(brier_score_loss(sp["y_val"], raw_val_probs))
    cal_brier = float(brier_score_loss(sp["y_val"], cal_val_probs))
    use_calibrator = cal_brier < raw_brier
    final_val_probs = cal_val_probs if use_calibrator else raw_val_probs
    active_calibrator = cal_model if use_calibrator else None

    # --- 3. Threshold Sweep on Validation ---
    thresh_rows = []
    for th in [0.30, 0.40, 0.50, 0.60, 0.70, 0.80, 0.90]:
        m_th = compute_classification_metrics(sp["y_val"], final_val_probs, threshold=th)
        inc_th = evaluate_incident_level_lead_times(sp["df_val"], final_val_probs, threshold=th)
        thresh_rows.append(
            {
                "threshold_pct": int(round(th * 100)),
                "precision": m_th["precision"],
                "recall": m_th["recall"],
                "f1": m_th["f1"],
                "missed_excursions": m_th["fn"],
                "false_alarms": m_th["fp"],
                "episodes_predicted_within_30m": inc_th["predicted_episodes_within_30m"],
                "mean_lead_time_min": inc_th["mean_lead_time_min"],
            }
        )
    thresh_df = pd.DataFrame(thresh_rows)
    # Operational alert threshold: highest F1 balancing recall & precision on validation (ties favor lower threshold for higher recall)
    best_th_row = thresh_df.sort_values(["f1", "recall"], ascending=[False, False]).iloc[0]
    selected_threshold = float(best_th_row["threshold_pct"]) / 100.0

    # --- 4. Freeze Predictive Bundle & Evaluate ONCE on Held-Out Test ---
    pred_bundle = {
        "model": selected_model,
        "calibrator": active_calibrator,
        "model_name": selected_cid,
        "model_family": best_row["model_family"],
        "features": MODEL1_FEATURES,
        "threshold": selected_threshold,
        "version": "1.0.0",
    }
    test_probs = (
        active_calibrator.predict_proba(sp["X_test"])[:, 1]
        if active_calibrator is not None
        else get_positive_class_probabilities(selected_model, sp["X_test"])
    )
    in_range_test = (sp["X_test"]["is_currently_in_excursion"] == 0).to_numpy()
    test_obs_metrics = compute_classification_metrics(sp["y_test"], test_probs, threshold=selected_threshold)
    test_prev_metrics = compute_classification_metrics(
        sp["y_test"][in_range_test], test_probs[in_range_test], threshold=selected_threshold
    )
    test_inc_metrics = evaluate_incident_level_lead_times(sp["df_test"], test_probs, threshold=selected_threshold)

    # Diagnostic plots: ROC/PR, Reliability Diagram, Confusion Matrices
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for fam, probs in val_probs_by_family.items():
        fpr_v, tpr_v, _ = roc_curve(sp["y_val"], probs)
        prec_v, rec_v, _ = precision_recall_curve(sp["y_val"], probs)
        axes[0].plot(fpr_v, tpr_v, label=f"{fam} (AUC={roc_auc_score(sp['y_val'], probs):.3f})")
        axes[1].plot(rec_v, prec_v, label=f"{fam} (AP={average_precision_score(sp['y_val'], probs):.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Validation ROC Curves")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(fontsize=8)
    axes[1].set_title("Validation Precision-Recall Curves")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(figures_dir / "roc_pr_curves.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    prob_true_r, prob_pred_r = calibration_curve(sp["y_val"], raw_val_probs, n_bins=6, strategy="uniform")
    prob_true_c, prob_pred_c = calibration_curve(sp["y_val"], cal_val_probs, n_bins=6, strategy="uniform")
    ax.plot([0, 1], [0, 1], "k--", label="Perfectly Calibrated")
    ax.plot(prob_pred_r, prob_true_r, "o-", label=f"Raw {selected_cid} (Brier={raw_brier:.4f})")
    ax.plot(prob_pred_c, prob_true_c, "s--", label=f"Sigmoid Calibrated (Brier={cal_brier:.4f})")
    ax.set_xlabel("Mean Predicted Probability")
    ax.set_ylabel("Observed Positive Frequency")
    ax.set_title("Validation Reliability Diagram")
    ax.legend()
    fig.tight_layout()
    fig.savefig(figures_dir / "reliability_diagram.png", dpi=150)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    cm_val = confusion_matrix(sp["y_val"], (final_val_probs >= selected_threshold).astype(int), labels=[0, 1])
    cm_test = confusion_matrix(sp["y_test"], (test_probs >= selected_threshold).astype(int), labels=[0, 1])
    for ax, cm, ttl in [(axes[0], cm_val, "Validation Confusion Matrix"), (axes[1], cm_test, "Held-Out Test Confusion Matrix")]:
        im = ax.imshow(cm, cmap="Blues")
        ax.set_xticks([0, 1], labels=["Pred 0", "Pred 1"])
        ax.set_yticks([0, 1], labels=["True 0", "True 1"])
        ax.set_title(ttl)
        for i in range(2):
            for j in range(2):
                ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black", fontsize=12)
    fig.tight_layout()
    fig.savefig(figures_dir / "confusion_matrices.png", dpi=150)
    plt.close(fig)

    # --- 5. SHAP Explainability ---
    shap_res = generate_shap_plots(pred_bundle, sp["X_train"], sp["X_val"], final_val_probs, sp["meta_val"], figures_dir)

    # --- 6. Anomaly Model Comparison & Evaluation ---
    asp = load_anomaly_splits(cfg)
    tr_a, va_a, te_a = asp["df_train"], asp["df_val"], asp["df_test"]
    va_rel = va_a[va_a["eval_label"].isin(["verified_anomaly", "verified_normal"])].copy()
    y_va_a = (va_rel["eval_label"] == "verified_anomaly").astype(int).to_numpy()
    te_rel = te_a[te_a["eval_label"].isin(["verified_anomaly", "verified_normal"])].copy()
    y_te_a = (te_rel["eval_label"] == "verified_anomaly").astype(int).to_numpy()

    anom_rows = []
    stat_b = fit_statistical_baseline(tr_a)
    _, stat_f = score_statistical_baseline(va_rel, stat_b)
    anom_rows.append(
        {
            "method": "StatisticalBaseline_Z3",
            "params": "z>=3.0",
            "precision": round(float(precision_score(y_va_a, stat_f, zero_division=0)), 4),
            "recall": round(float(recall_score(y_va_a, stat_f, zero_division=0)), 4),
            "f1": round(float(f1_score(y_va_a, stat_f, zero_division=0)), 4),
            "fpr": round(float(stat_f[y_va_a == 0].mean()), 4),
        }
    )

    if_bundles: Dict[str, Any] = {}
    for norm_only in (False, True):
        for cont in cfg["anomaly_detection"]["contamination_candidates"]:
            ib = fit_isolation_forest_candidate(
                tr_a, MODEL2_CONTEXT_FEATURES, contamination=cont, normal_only=norm_only,
                random_state=int(cfg["anomaly_detection"]["random_state"]),
            )
            _, iff = score_isolation_forest(va_rel, ib)
            key = f"IsolationForest_norm{norm_only}_c{cont}"
            if_bundles[key] = ib
            anom_rows.append(
                {
                    "method": key,
                    "params": f"normal_only={norm_only}, cont={cont}",
                    "precision": round(float(precision_score(y_va_a, iff, zero_division=0)), 4),
                    "recall": round(float(recall_score(y_va_a, iff, zero_division=0)), 4),
                    "f1": round(float(f1_score(y_va_a, iff, zero_division=0)), 4),
                    "fpr": round(float(iff[y_va_a == 0].mean()), 4),
                }
            )

    res_b = fit_prediction_residual_model(tr_a, va_a, random_state=int(cfg["anomaly_detection"]["random_state"]))
    _, res_f, _ = score_prediction_residual(va_rel, res_b)
    anom_rows.append(
        {
            "method": "PredictionResidualRF",
            "params": f"thresh={res_b['residual_threshold_c']}C",
            "precision": round(float(precision_score(y_va_a, res_f, zero_division=0)), 4),
            "recall": round(float(recall_score(y_va_a, res_f, zero_division=0)), 4),
            "f1": round(float(f1_score(y_va_a, res_f, zero_division=0)), 4),
            "fpr": round(float(res_f[y_va_a == 0].mean()), 4),
        }
    )

    anom_comp_df = pd.DataFrame(anom_rows).sort_values(["f1", "precision"], ascending=[False, False]).reset_index(drop=True)
    # Pick best IsolationForest candidate with FPR <= 0.05 on validation
    if_cands = anom_comp_df[anom_comp_df["method"].str.startswith("IsolationForest") & (anom_comp_df["fpr"] <= 0.05)]
    best_if_key = if_cands.iloc[0]["method"] if len(if_cands) else anom_comp_df[anom_comp_df["method"].str.startswith("IsolationForest")].iloc[0]["method"]
    selected_anomaly_bundle = if_bundles[best_if_key]

    # Evaluate selected ML Isolation Forest + Combined (ML + Physical Rules) on Val and Test
    def _eval_anomaly_split(df_rel: pd.DataFrame, y_true_a: np.ndarray) -> Dict[str, Any]:
        _, ml_f = score_isolation_forest(df_rel, selected_anomaly_bundle)
        comb_f = np.array(
            [1 if detect_anomalies(df_rel.iloc[i], selected_anomaly_bundle, cfg)["anomaly_flag"] else 0 for i in range(len(df_rel))],
            dtype=int,
        )
        # Separate independently corroborated (Fault/Incident) vs rule-derived (gap/spike)
        indep_mask = (df_rel["anomaly_category"].isin(["equipment_risk", "excursion"])).to_numpy()

        # Episode-level anomaly detection metrics per shipment
        ep_total = 0
        ep_det_ml = 0
        ep_det_comb = 0
        delays_ml: List[float] = []
        delays_comb: List[float] = []
        ep_work = df_rel.copy()
        ep_work["ml_f"] = ml_f
        ep_work["comb_f"] = comb_f
        for _, grp in ep_work.groupby("shipment_id", sort=True):
            grp = grp.sort_values("ts_utc")
            anom_rows = grp[grp["eval_label"] == "verified_anomaly"]
            if len(anom_rows) == 0:
                continue
            ep_total += 1
            t_onset = anom_rows["ts_utc"].iloc[0]
            ml_hits = anom_rows[anom_rows["ml_f"] == 1]
            if len(ml_hits) > 0:
                ep_det_ml += 1
                delays_ml.append(float((ml_hits["ts_utc"].iloc[0] - t_onset).total_seconds() / 60.0))
            comb_hits = anom_rows[anom_rows["comb_f"] == 1]
            if len(comb_hits) > 0:
                ep_det_comb += 1
                delays_comb.append(float((comb_hits["ts_utc"].iloc[0] - t_onset).total_seconds() / 60.0))

        return {
            "ml_only": {
                "precision": round(float(precision_score(y_true_a, ml_f, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true_a, ml_f, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true_a, ml_f, zero_division=0)), 4),
                "fpr": round(float(ml_f[y_true_a == 0].mean()), 4),
                "indep_corroborated_recall": round(float(ml_f[indep_mask].mean()), 4) if indep_mask.any() else np.nan,
                "episodes_detected": ep_det_ml,
                "episodes_missed": ep_total - ep_det_ml,
                "episodes_total": ep_total,
                "mean_detection_delay_min": round(float(np.mean(delays_ml)), 2) if delays_ml else np.nan,
            },
            "combined_ml_plus_rules": {
                "precision": round(float(precision_score(y_true_a, comb_f, zero_division=0)), 4),
                "recall": round(float(recall_score(y_true_a, comb_f, zero_division=0)), 4),
                "f1": round(float(f1_score(y_true_a, comb_f, zero_division=0)), 4),
                "fpr": round(float(comb_f[y_true_a == 0].mean()), 4),
                "indep_corroborated_recall": round(float(comb_f[indep_mask].mean()), 4) if indep_mask.any() else np.nan,
                "episodes_detected": ep_det_comb,
                "episodes_missed": ep_total - ep_det_comb,
                "episodes_total": ep_total,
                "mean_detection_delay_min": round(float(np.mean(delays_comb)), 2) if delays_comb else np.nan,
            },
        }

    anom_val_detail = _eval_anomaly_split(va_rel, y_va_a)
    anom_test_detail = _eval_anomaly_split(te_rel, y_te_a)
    synth_df = evaluate_synthetic_anomaly_scenarios(selected_anomaly_bundle, cfg)

    # --- 7. Save Models & Metadata ---
    pred_path = save_predictive_model(pred_bundle, cfg)
    anom_path, preproc_path = save_anomaly_artifacts(selected_anomaly_bundle, cfg)
    metadata = {
        "predictive_model": {
            "model_name": selected_cid,
            "model_family": str(best_row["model_family"]),
            "features": MODEL1_FEATURES,
            "threshold": selected_threshold,
            "calibrated": use_calibrator,
            "val_metrics": best_row.to_dict(),
            "test_obs_metrics": test_obs_metrics,
            "test_preventive_metrics": test_prev_metrics,
            "test_incident_metrics": {k: v for k, v in test_inc_metrics.items() if k != "episode_details"},
        },
        "anomaly_model": {
            "selected_candidate": best_if_key,
            "model_type": "IsolationForest",
            "features": MODEL2_CONTEXT_FEATURES,
            "contamination": selected_anomaly_bundle["contamination"],
            "score_threshold": selected_anomaly_bundle["score_threshold"],
            "val_detail": anom_val_detail,
            "test_detail": anom_test_detail,
        },
        "version": "1.0.0",
    }
    meta_path = models_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(metadata, indent=2, default=str), encoding="utf-8")

    # --- 8. Write Evaluation Markdown Reports ---
    pred_md = [
        "# Phase 6 — Predictive Model Evaluation & Explainability Report",
        "",
        "## 1. Validation Model Comparison (Threshold = 0.50)",
        df_to_markdown(val_comp_df),
        "",
        "## 2. Selected Model & Calibration Check",
        f"- **Selected Model**: `{selected_cid}` (`{best_row['model_family']}`)",
        f"- **Raw Validation Brier Score**: `{raw_brier:.4f}` vs **Grouped Sigmoid Calibrated Brier Score**: `{cal_brier:.4f}` (`use_calibrator = {use_calibrator}`)",
        f"- **Selected Operational Alert Threshold**: `{int(selected_threshold * 100)}%` (`{selected_threshold}`)",
        "",
        "## 3. Validation Threshold Sweep",
        df_to_markdown(thresh_df),
        "",
        "## 4. Final Held-Out Test Evaluation (Frozen Model)",
        f"- **Observation-level Test Metrics**: `{test_obs_metrics}`",
        f"- **Preventive-only Test Metrics (`is_currently_in_excursion == 0`)**: `{test_prev_metrics}`",
        f"- **Incident-level Test Metrics**: `{ {k: v for k, v in test_inc_metrics.items() if k != 'episode_details'} }`",
        "",
        "### Held-Out Test Episode Details",
        df_to_markdown(test_inc_metrics["episode_details"]),
        "",
        "## 5. Top 15 Global SHAP Features (Validation)",
        df_to_markdown(shap_res["importance_df"].head(15)),
        "",
        "### High-Risk Preventive Explanation Sample",
        f"- **Observation**: `{shap_res['high_risk_meta']['shipment_id']}` @ `{shap_res['high_risk_meta']['ts_utc']}`, prob=`{shap_res['high_risk_prob']:.4f}`",
        *[f"  - {r}" for r in shap_res["high_risk_explanation"]["human_readable_reasons"]],
        "",
        "### Low-Risk Sample Explanation",
        f"- **Observation**: `{shap_res['low_risk_meta']['shipment_id']}` @ `{shap_res['low_risk_meta']['ts_utc']}`, prob=`{shap_res['low_risk_prob']:.4f}`",
        *[f"  - {r}" for r in shap_res["low_risk_explanation"]["human_readable_reasons"]],
    ]
    (reports_dir / "prediction_evaluation.md").write_text("\n".join(pred_md), encoding="utf-8")

    anom_md = [
        "# Phase 6 — Anomaly Detection Evaluation Report",
        "",
        "## 1. Validation Method Comparison (Reliable Reference Labels Only)",
        "- Note: `suspected_anomaly` and `unlabeled` rows are excluded from negative/positive counts so uncertain rows are never treated as confirmed normals.",
        df_to_markdown(anom_comp_df),
        "",
        f"## 2. Selected Anomaly Model: `{best_if_key}`",
        f"- **Validation (ML-only vs Combined ML + Physical Rules)**: `{anom_val_detail}`",
        f"- **Held-Out Test (ML-only vs Combined ML + Physical Rules)**: `{anom_test_detail}`",
        "",
        "## 3. Controlled Synthetic Anomaly Scenarios (Evaluated Separately from Real Data)",
        df_to_markdown(synth_df),
        "",
        "## 4. Honest Limitations",
        "- Real-data `verified_anomaly` labels combine independently corroborated events (`Fault` status, `S2 Carrier Incidents`, `S1 Alert Activity`) with rule-derived labels (monitoring gaps, `|S1-S2|>3°C` spikes); `indep_corroborated_recall` is reported separately above.",
        "- Monitoring gaps are intentionally handled via deterministic timestamp rules rather than Isolation Forest alone.",
    ]
    (reports_dir / "anomaly_evaluation.md").write_text("\n".join(anom_md), encoding="utf-8")

    return {
        "val_comparison": val_comp_df,
        "threshold_sweep": thresh_df,
        "test_obs_metrics": test_obs_metrics,
        "test_prev_metrics": test_prev_metrics,
        "test_inc_metrics": test_inc_metrics,
        "anom_comparison": anom_comp_df,
        "anom_val_detail": anom_val_detail,
        "anom_test_detail": anom_test_detail,
        "synthetic_scenarios": synth_df,
        "shap_results": shap_res,
        "model_paths": {
            "predictive_model": pred_path,
            "anomaly_model": anom_path,
            "preprocessing": preproc_path,
            "metadata": meta_path,
        },
    }


if __name__ == "__main__":
    out = run_phase6_evaluation()
    print("Phase 6 complete.")
    print("Predictive model saved:", out["model_paths"]["predictive_model"])
    print("Test obs metrics:", out["test_obs_metrics"])
    print("Test preventive metrics:", out["test_prev_metrics"])
    print("Test incident metrics:", {k: v for k, v in out["test_inc_metrics"].items() if k != "episode_details"})
    print("Anomaly Test detail:", out["anom_test_detail"])
