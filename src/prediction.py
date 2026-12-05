"""Phase 4: Temperature Excursion Prediction Models, Trend Guardrail, and Reusable Inference."""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import load_config, resolve_path
from src.feature_engineering import MODEL1_FEATURES


def load_predictive_splits(
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Load train, val, and test partitions for Model 1, excluding uncertain targets."""
    cfg = cfg or load_config()
    proc_dir = resolve_path(cfg["paths"]["processed_data_dir"], cfg)
    target_col = cfg["prediction"]["target_column"]

    splits: Dict[str, Any] = {}
    for split_name in ("train", "val", "test"):
        pq_path = proc_dir / f"model1_{split_name}.parquet"
        if pq_path.exists():
            df = pd.read_parquet(pq_path)
        else:
            full_csv = proc_dir / "model1_features_targets.csv"
            df = pd.read_csv(full_csv, parse_dates=["ts_utc", "ts_ist", "prediction_time_utc"])
            df = df[df["split"] == split_name].copy()

        # Exclude uncertain targets (NaN) from supervised training and evaluation
        valid = df[df["is_valid_supervised_label"] & df[target_col].notna()].copy()
        valid = valid.sort_values(["shipment_id", "ts_utc"]).reset_index(drop=True)

        X = valid[MODEL1_FEATURES].copy()
        y = valid[target_col].astype(int).to_numpy()
        meta_cols = [c for c in valid.columns if c not in MODEL1_FEATURES]
        meta = valid[meta_cols].copy()

        splits[f"X_{split_name}"] = X
        splits[f"y_{split_name}"] = y
        splits[f"meta_{split_name}"] = meta
        splits[f"df_{split_name}"] = valid

    return splits


def predict_temperature_trend_baseline(
    X: pd.DataFrame, horizon_min: int = 30
) -> Tuple[np.ndarray, np.ndarray]:
    """Simple physics/engineering baseline: project current temperature by recent trend over 30 min."""
    temp = X["internal_temp_c"].to_numpy(dtype=float)
    trend = X["temp_trend_30m_c_per_min"].to_numpy(dtype=float)
    fallback_rate = X["temp_rate_c_per_min"].to_numpy(dtype=float)
    use_rate = np.where(np.isnan(trend), np.where(np.isnan(fallback_rate), 0.0, fallback_rate), trend)

    projected = temp + use_rate * float(horizon_min)
    max_c = X["max_c"].to_numpy(dtype=float)
    min_c = X["min_c"].to_numpy(dtype=float)

    # Convert signed closeness/overshoot relative to limits into a smooth 0-1 pseudo-score
    overshoot = np.maximum(projected - max_c, min_c - projected)
    overshoot = np.where(np.isnan(overshoot), -5.0, overshoot)
    probs = 1.0 / (1.0 + np.exp(-2.0 * overshoot))
    preds = (overshoot > 0.0).astype(int)
    return probs, preds


def get_positive_class_probabilities(model: Any, X: pd.DataFrame) -> np.ndarray:
    """Safely return probability for positive class (label == 1) using model.classes_ ordering."""
    probs = model.predict_proba(X)
    if hasattr(model, "classes_"):
        classes = list(model.classes_)
        pos_idx = classes.index(1)
    else:
        pos_idx = 1
    return np.asarray(probs[:, pos_idx], dtype=float)


def _quick_val_metrics(y_true: np.ndarray, probs: np.ndarray, X_val: pd.DataFrame, threshold: float = 0.5) -> Dict[str, float]:
    preds = (probs >= threshold).astype(int)
    in_range_mask = (X_val["is_currently_in_excursion"] == 0).to_numpy()
    prev_ap = (
        float(average_precision_score(y_true[in_range_mask], probs[in_range_mask]))
        if y_true[in_range_mask].sum() > 0
        else np.nan
    )
    prev_rec = (
        float(recall_score(y_true[in_range_mask], preds[in_range_mask], zero_division=0))
        if y_true[in_range_mask].sum() > 0
        else np.nan
    )
    return {
        "val_roc_auc": float(roc_auc_score(y_true, probs)),
        "val_pr_auc": float(average_precision_score(y_true, probs)),
        "val_f1": float(f1_score(y_true, preds, zero_division=0)),
        "val_precision": float(precision_score(y_true, preds, zero_division=0)),
        "val_recall": float(recall_score(y_true, preds, zero_division=0)),
        "val_brier": float(brier_score_loss(y_true, probs)),
        "val_preventive_pr_auc": prev_ap,
        "val_preventive_recall_at_50": prev_rec,
    }


def train_and_tune_candidates(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    meta_val: pd.DataFrame,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Train Logistic Regression, LightGBM, XGBoost, CatBoost, and Trend baseline on train; tune on val."""
    # Lazy-import gradient boosting training libraries so cloud inference stays lightweight
    from catboost import CatBoostClassifier
    from lightgbm import LGBMClassifier
    from xgboost import XGBClassifier

    cfg = cfg or load_config()
    seed = int(cfg["splitting"]["random_seed"])
    n_pos = int((y_train == 1).sum())
    n_neg = int((y_train == 0).sum())
    pos_weight = float(n_neg / max(n_pos, 1))

    candidates: List[Dict[str, Any]] = []
    trained_models: Dict[str, Any] = {}

    # 1. Simple Engineering Trend Baseline
    trend_probs, trend_preds = predict_temperature_trend_baseline(X_val, cfg["prediction"]["horizon_minutes"])
    m_trend = _quick_val_metrics(y_val, trend_probs, X_val, threshold=0.5)
    candidates.append(
        {
            "candidate_id": "trend_baseline",
            "model_family": "TemperatureTrendBaseline",
            "weighting": "none",
            "params": {"horizon_min": cfg["prediction"]["horizon_minutes"]},
            **m_trend,
        }
    )

    # 2. Logistic Regression (train-only median imputation + StandardScaler)
    for weight_label, cw in [("default", None), ("balanced", "balanced")]:
        lr_pipe = Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, class_weight=cw, random_state=seed)),
            ]
        )
        lr_pipe.fit(X_train, y_train)
        probs = get_positive_class_probabilities(lr_pipe, X_val)
        cid = f"logreg_{weight_label}"
        trained_models[cid] = lr_pipe
        candidates.append(
            {
                "candidate_id": cid,
                "model_family": "LogisticRegression",
                "weighting": weight_label,
                "params": {"C": 1.0, "class_weight": str(cw)},
                **_quick_val_metrics(y_val, probs, X_val),
            }
        )

    # 3. LightGBM (handles NaNs natively; small manual grid appropriate for 34 train shipments)
    lgbm_grid = [
        {"n_estimators": 60, "learning_rate": 0.05, "max_depth": 3, "num_leaves": 7, "min_child_samples": 15, "reg_lambda": 1.0, "class_weight": None},
        {"n_estimators": 100, "learning_rate": 0.03, "max_depth": 3, "num_leaves": 7, "min_child_samples": 15, "reg_lambda": 5.0, "class_weight": None},
        {"n_estimators": 120, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 12, "min_child_samples": 20, "reg_lambda": 5.0, "class_weight": None},
        {"n_estimators": 60, "learning_rate": 0.05, "max_depth": 3, "num_leaves": 7, "min_child_samples": 15, "reg_lambda": 1.0, "class_weight": "balanced"},
        {"n_estimators": 100, "learning_rate": 0.03, "max_depth": 3, "num_leaves": 7, "min_child_samples": 15, "reg_lambda": 5.0, "class_weight": "balanced"},
        {"n_estimators": 120, "learning_rate": 0.03, "max_depth": 4, "num_leaves": 12, "min_child_samples": 20, "reg_lambda": 5.0, "class_weight": "balanced"},
    ]
    for idx, params in enumerate(lgbm_grid):
        model = LGBMClassifier(**params, subsample=0.8, colsample_bytree=0.8, random_state=seed, n_jobs=1, verbose=-1)
        model.fit(X_train, y_train)
        probs = get_positive_class_probabilities(model, X_val)
        w_lbl = "balanced" if params["class_weight"] == "balanced" else "default"
        cid = f"lightgbm_{w_lbl}_{idx}"
        trained_models[cid] = model
        candidates.append(
            {
                "candidate_id": cid,
                "model_family": "LightGBM",
                "weighting": w_lbl,
                "params": params,
                **_quick_val_metrics(y_val, probs, X_val),
            }
        )

    # 4. XGBoost (handles NaNs natively; small manual grid)
    xgb_grid = [
        {"n_estimators": 60, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 3, "reg_lambda": 2.0, "scale_pos_weight": 1.0},
        {"n_estimators": 100, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 5, "reg_lambda": 5.0, "scale_pos_weight": 1.0},
        {"n_estimators": 60, "learning_rate": 0.05, "max_depth": 3, "min_child_weight": 3, "reg_lambda": 2.0, "scale_pos_weight": pos_weight},
        {"n_estimators": 100, "learning_rate": 0.03, "max_depth": 3, "min_child_weight": 5, "reg_lambda": 5.0, "scale_pos_weight": pos_weight},
    ]
    for idx, params in enumerate(xgb_grid):
        model = XGBClassifier(
            **params,
            subsample=0.8,
            colsample_bytree=0.8,
            eval_metric="logloss",
            random_state=seed,
            n_jobs=1,
        )
        model.fit(X_train, y_train)
        probs = get_positive_class_probabilities(model, X_val)
        w_lbl = "balanced" if params["scale_pos_weight"] > 1.0 else "default"
        cid = f"xgboost_{w_lbl}_{idx}"
        trained_models[cid] = model
        candidates.append(
            {
                "candidate_id": cid,
                "model_family": "XGBoost",
                "weighting": w_lbl,
                "params": params,
                **_quick_val_metrics(y_val, probs, X_val),
            }
        )

    # 5. CatBoost (handles NaNs natively; small manual grid)
    cb_grid = [
        {"iterations": 80, "learning_rate": 0.05, "depth": 3, "l2_leaf_reg": 3.0, "auto_class_weights": None},
        {"iterations": 140, "learning_rate": 0.03, "depth": 4, "l2_leaf_reg": 6.0, "auto_class_weights": None},
        {"iterations": 80, "learning_rate": 0.05, "depth": 3, "l2_leaf_reg": 3.0, "auto_class_weights": "Balanced"},
        {"iterations": 140, "learning_rate": 0.03, "depth": 4, "l2_leaf_reg": 6.0, "auto_class_weights": "Balanced"},
    ]
    for idx, params in enumerate(cb_grid):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            model = CatBoostClassifier(**params, random_seed=seed, verbose=0)
            model.fit(X_train, y_train)
        probs = get_positive_class_probabilities(model, X_val)
        w_lbl = "balanced" if params["auto_class_weights"] == "Balanced" else "default"
        cid = f"catboost_{w_lbl}_{idx}"
        trained_models[cid] = model
        candidates.append(
            {
                "candidate_id": cid,
                "model_family": "CatBoost",
                "weighting": w_lbl,
                "params": params,
                **_quick_val_metrics(y_val, probs, X_val),
            }
        )

    results_df = pd.DataFrame(candidates).sort_values(
        ["val_pr_auc", "val_preventive_pr_auc", "val_roc_auc"], ascending=[False, False, False]
    ).reset_index(drop=True)

    # Pick best candidate per model family on validation PR-AUC (and preventive PR-AUC tie-break)
    best_per_family = (
        results_df.groupby("model_family", sort=False).first().reset_index()
    )

    return {
        "all_candidates": results_df,
        "best_per_family": best_per_family,
        "trained_models": trained_models,
        "train_class_counts": {"neg": n_neg, "pos": n_pos, "pos_weight": round(pos_weight, 3)},
    }


def check_lower_temperature_guardrail(
    observation: Dict[str, Any] | pd.Series, cfg: Dict[str, Any] | None = None
) -> Dict[str, Any]:
    """Physical trend guardrail for lower-temperature excursions (not represented in historical training data)."""
    cfg = cfg or load_config()
    g_cfg = cfg["prediction"]["lower_temp_guardrail"]

    cur_temp = float(observation.get("internal_temp_c", np.nan))
    min_c = float(observation.get("min_c", np.nan))
    trend = observation.get("temp_trend_30m_c_per_min", np.nan)
    rate = observation.get("temp_rate_c_per_min", np.nan)
    used_rate = float(trend) if pd.notna(trend) else (float(rate) if pd.notna(rate) else np.nan)

    n_readings = float(observation.get("causal_window_reading_count_30m", 0) or 0)
    staleness = observation.get("time_since_last_s1_reading_min", 0.0)
    staleness_val = float(staleness) if pd.notna(staleness) else 0.0

    horizon = float(cfg["prediction"]["horizon_minutes"])
    is_fresh = (n_readings >= g_cfg["min_trend_readings"]) and (staleness_val <= g_cfg["max_staleness_min"])

    if np.isnan(cur_temp) or np.isnan(min_c):
        return {
            "lower_temp_guardrail_flag": False,
            "is_actual_lower_breach": False,
            "estimated_temp_30m": np.nan,
            "data_reliable_for_trend": False,
            "reason": "Missing temperature or minimum product limit.",
        }

    is_actual_below = cur_temp < min_c
    estimated_30m = cur_temp + used_rate * horizon if not np.isnan(used_rate) else np.nan
    negative_trend = (not np.isnan(used_rate)) and (used_rate <= g_cfg["negative_rate_threshold_c_per_min"])

    projected_breach = bool(
        is_fresh and negative_trend and (not np.isnan(estimated_30m)) and (estimated_30m < min_c)
    )
    flag = bool(is_actual_below or projected_breach)

    if is_actual_below:
        reason = f"Actual lower-limit breach: {cur_temp:.2f}°C < min {min_c:.2f}°C."
    elif projected_breach:
        reason = (
            f"Physical trend guardrail: cooling rate {used_rate:.4f}°C/min projects "
            f"{estimated_30m:.2f}°C in 30 min (< min {min_c:.2f}°C). Rule-based warning (not ML probability)."
        )
    else:
        reason = "No lower-temperature excursion or downward breach trend."

    return {
        "lower_temp_guardrail_flag": flag,
        "is_actual_lower_breach": is_actual_below,
        "estimated_temp_30m": round(float(estimated_30m), 3) if not np.isnan(estimated_30m) else np.nan,
        "data_reliable_for_trend": bool(is_fresh),
        "reason": reason,
    }


def predict_excursion(
    observation: Dict[str, Any] | pd.Series | pd.DataFrame,
    model_bundle: Dict[str, Any],
    threshold: float | None = None,
    cfg: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    """Reusable single-observation excursion prediction returning probability, risk %, flag, and guardrail."""
    cfg = cfg or load_config()
    if isinstance(observation, pd.DataFrame):
        if len(observation) != 1:
            raise ValueError("predict_excursion expects a single observation row.")
        obs_series = observation.iloc[0]
        obs_df = observation[model_bundle["features"]].copy()
    elif isinstance(observation, pd.Series):
        obs_series = observation
        obs_df = pd.DataFrame([observation.to_dict()])[model_bundle["features"]]
    else:
        obs_series = pd.Series(observation)
        obs_df = pd.DataFrame([observation])[model_bundle["features"]]

    model = model_bundle["model"]
    calibrator = model_bundle.get("calibrator")
    used_threshold = float(threshold if threshold is not None else model_bundle["threshold"])

    raw_prob = float(get_positive_class_probabilities(model, obs_df)[0])
    if calibrator is not None:
        prob = float(calibrator.predict_proba(obs_df)[0, 1])
    else:
        prob = raw_prob

    guardrail = check_lower_temperature_guardrail(obs_series, cfg)

    pred_ts = obs_series.get("prediction_time_utc", obs_series.get("ts_utc", pd.NaT))
    return {
        "excursion_probability": round(prob, 6),
        "raw_model_probability": round(raw_prob, 6),
        "risk_percentage": round(prob * 100.0, 2),
        "predicted_excursion_flag": bool(prob >= used_threshold),
        "lower_temp_guardrail_flag": guardrail["lower_temp_guardrail_flag"],
        "lower_temp_guardrail_details": guardrail,
        "prediction_timestamp": pred_ts,
        "model_name": model_bundle["model_name"],
        "threshold_used": used_threshold,
    }


def save_predictive_model(
    model_bundle: Dict[str, Any],
    cfg: Dict[str, Any] | None = None,
) -> Path:
    """Save selected predictive model bundle to models/predictive_model.joblib."""
    cfg = cfg or load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"], cfg)
    models_dir.mkdir(parents=True, exist_ok=True)
    out_path = models_dir / "predictive_model.joblib"
    joblib.dump(model_bundle, out_path)
    return out_path


def load_predictive_model(cfg: Dict[str, Any] | None = None) -> Dict[str, Any]:
    """Load saved predictive model bundle."""
    cfg = cfg or load_config()
    models_dir = resolve_path(cfg["paths"]["models_dir"], cfg)
    return joblib.load(models_dir / "predictive_model.joblib")
