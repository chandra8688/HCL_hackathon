"""Phase 6: Model Explainability using SHAP and Deterministic Template Summaries (No LLMs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from src.feature_engineering import MODEL1_FEATURES


FEATURE_LABELS: Dict[str, str] = {
    "dist_to_upper_limit_c": "Distance to upper temperature limit (°C)",
    "dist_to_lower_limit_c": "Distance to lower temperature limit (°C)",
    "min_margin_to_limit_c": "Minimum margin to product limit (°C)",
    "temp_pct_of_range": "Position within permitted temperature range",
    "is_currently_in_excursion": "Currently outside permitted limits",
    "internal_temp_c": "Current internal temperature (°C)",
    "s1_temp_c": "S1 logistics temperature (°C)",
    "temp_trend_30m_c_per_min": "30-minute temperature trend (°C/min)",
    "temp_trend_20m_c_per_min": "20-minute temperature trend (°C/min)",
    "temp_trend_10m_c_per_min": "10-minute temperature trend (°C/min)",
    "temp_rate_c_per_min": "Instantaneous temperature rate (°C/min)",
    "temp_change_10m": "Recent temperature change (°C)",
    "rolling_temp_max_30m": "30-min rolling max temperature (°C)",
    "rolling_temp_mean_30m": "30-min rolling mean temperature (°C)",
    "rolling_temp_std_30m": "30-min rolling temperature std dev (°C)",
    "compressor_util_pct": "Compressor utilization (%)",
    "compressor_util_change_30m": "30-min compressor utilization change (%)",
    "ambient_c": "Ambient temperature (°C)",
    "ambient_minus_internal_c": "Ambient minus internal gradient (°C)",
    "door_open": "Door open status",
    "door_open_freq_30m": "30-min door open frequency",
    "refrigeration_fault_flag": "Active refrigeration fault flag",
    "humidity_pct": "Compartment humidity (%)",
    "speed_kmph": "Vehicle speed (km/h)",
}


def build_shap_explainer(model: Any, X_background: pd.DataFrame) -> Any:
    """Create a SHAP explainer appropriate for the selected model family."""
    model_cls = type(model).__name__
    if model_cls in ("LGBMClassifier", "XGBClassifier", "CatBoostClassifier"):
        return shap.TreeExplainer(model)
    if hasattr(model, "named_steps") and "clf" in model.named_steps:
        # Pipeline(imputer -> scaler -> LogisticRegression)
        X_bg_t = model[:-1].transform(X_background)
        return shap.LinearExplainer(model.named_steps["clf"], X_bg_t)
    return shap.Explainer(model.predict_proba, X_background.fillna(X_background.median()))


def _extract_positive_shap_values(shap_obj: Any, model: Any, X: pd.DataFrame) -> Tuple[np.ndarray, float]:
    """Return 2D SHAP array (n_samples, n_features) for positive class (raw score / log-odds)."""
    model_cls = type(model).__name__
    if model_cls in ("LGBMClassifier", "XGBClassifier", "CatBoostClassifier"):
        raw = shap_obj.shap_values(X)
        base = shap_obj.expected_value
        if isinstance(raw, list):
            vals = np.asarray(raw[1], dtype=float)
            base_val = float(base[1]) if isinstance(base, (list, np.ndarray)) else float(base)
        elif np.asarray(raw).ndim == 3:
            vals = np.asarray(raw[:, :, 1], dtype=float)
            base_val = float(base[1]) if isinstance(base, (list, np.ndarray)) else float(base)
        else:
            vals = np.asarray(raw, dtype=float)
            base_val = float(base[0]) if isinstance(base, (list, np.ndarray)) else float(base)
        return vals, base_val

    if hasattr(model, "named_steps") and "clf" in model.named_steps:
        X_t = model[:-1].transform(X)
        vals = np.asarray(shap_obj.shap_values(X_t), dtype=float)
        base_val = float(shap_obj.expected_value)
        return vals, base_val

    exp = shap_obj(X.fillna(0.0))
    vals = np.asarray(exp.values[:, :, 1] if exp.values.ndim == 3 else exp.values, dtype=float)
    base_val = float(np.mean(exp.base_values))
    return vals, base_val


def _format_factor_text(feature: str, value: float, shap_val: float) -> str:
    label = FEATURE_LABELS.get(feature, feature)
    direction = "increases" if shap_val > 0 else "decreases"
    val_str = "missing" if (value is None or np.isnan(value)) else f"{value:.3f}"
    return f"{label} = {val_str} ({direction} excursion log-odds by {shap_val:+.3f})"


def explain_prediction(
    observation: Dict[str, Any] | pd.Series | pd.DataFrame,
    model_bundle: Dict[str, Any],
    explainer: Any | None = None,
    X_background: pd.DataFrame | None = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Return top contributing features and template-based explanations for one observation."""
    features = model_bundle["features"]
    if isinstance(observation, pd.DataFrame):
        obs_df = observation[features].copy()
    elif isinstance(observation, pd.Series):
        obs_df = pd.DataFrame([observation.to_dict()])[features]
    else:
        obs_df = pd.DataFrame([observation])[features]

    model = model_bundle["model"]
    if explainer is None:
        bg = X_background[features] if X_background is not None else obs_df
        explainer = build_shap_explainer(model, bg)

    shap_vals, base_val = _extract_positive_shap_values(explainer, model, obs_df)
    row_shap = shap_vals[0]
    row_vals = obs_df.iloc[0]

    order = np.argsort(np.abs(row_shap))[::-1][:top_k]
    top_factors = []
    reasons = []
    for idx in order:
        feat = features[idx]
        val = float(row_vals[feat]) if pd.notna(row_vals[feat]) else np.nan
        sv = float(row_shap[idx])
        top_factors.append({"feature": feat, "value": None if np.isnan(val) else round(val, 4), "shap_log_odds": round(sv, 4)})
        reasons.append(_format_factor_text(feat, val, sv))

    return {
        "explanation_space": "raw_margin_log_odds",
        "base_value_log_odds": round(base_val, 4),
        "shap_sum_log_odds": round(float(base_val + np.sum(row_shap)), 4),
        "top_factors": top_factors,
        "human_readable_reasons": reasons,
        "disclaimer": "SHAP values explain model prediction contributions, not proven physical causality.",
    }


def generate_shap_plots(
    model_bundle: Dict[str, Any],
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    val_probs: np.ndarray,
    val_meta: pd.DataFrame,
    figures_dir: Path,
) -> Dict[str, Any]:
    """Generate global importance, summary plot, and local high/low-risk explanations."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    features = model_bundle["features"]
    model = model_bundle["model"]
    explainer = build_shap_explainer(model, X_train[features])
    shap_vals, base_val = _extract_positive_shap_values(explainer, model, X_val[features])

    mean_abs = np.abs(shap_vals).mean(axis=0)
    imp_df = pd.DataFrame({"feature": features, "mean_abs_shap": mean_abs}).sort_values(
        "mean_abs_shap", ascending=False
    ).reset_index(drop=True)

    # 1. Global Feature Importance bar plot
    top15 = imp_df.head(15).iloc[::-1]
    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.barh(top15["feature"], top15["mean_abs_shap"], color="steelblue")
    ax.set_xlabel("Mean |SHAP value| (impact on raw log-odds score)")
    ax.set_title(f"Global Feature Importance — {model_bundle['model_name']}")
    p_global = figures_dir / "shap_global_importance.png"
    fig.tight_layout()
    fig.savefig(p_global, dpi=150)
    plt.close(fig)

    # 2. SHAP Beeswarm Summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_vals, X_val[features], max_display=15, show=False)
    plt.title(f"SHAP Summary Plot (Raw Log-Odds) — {model_bundle['model_name']}")
    p_summary = figures_dir / "shap_summary.png"
    plt.tight_layout()
    plt.savefig(p_summary, dpi=150, bbox_inches="tight")
    plt.close()

    # 3. High-risk preventive observation (prefer currently in-range high prob, else max prob)
    in_range_pos = np.where((X_val["is_currently_in_excursion"].to_numpy() == 0) & (val_probs >= 0.5))[0]
    hi_idx = int(in_range_pos[np.argmax(val_probs[in_range_pos])]) if len(in_range_pos) else int(np.argmax(val_probs))
    lo_idx = int(np.argmin(val_probs))

    def _save_local_bar(idx: int, title: str, fname: str) -> Tuple[Path, Dict[str, Any]]:
        exp = explain_prediction(X_val.iloc[[idx]], model_bundle, explainer=explainer, top_k=8)
        f_df = pd.DataFrame(exp["top_factors"]).iloc[::-1]
        fig, ax = plt.subplots(figsize=(9, 4.5))
        colors = ["crimson" if v > 0 else "teal" for v in f_df["shap_log_odds"]]
        labels = [f"{r.feature} = {r.value}" for r in f_df.itertuples(index=False)]
        ax.barh(labels, f_df["shap_log_odds"], color=colors)
        ax.axvline(0.0, color="black", linewidth=0.8)
        ax.set_xlabel("SHAP contribution (log-odds)")
        ax.set_title(f"{title} ({val_meta.iloc[idx]['shipment_id']} @ {val_meta.iloc[idx]['ts_utc']}, prob={val_probs[idx]:.3f})")
        out_p = figures_dir / fname
        fig.tight_layout()
        fig.savefig(out_p, dpi=150)
        plt.close(fig)
        return out_p, exp

    p_hi, hi_exp = _save_local_bar(hi_idx, "High-Risk Preventive Explanation", "shap_local_high_risk.png")
    p_lo, lo_exp = _save_local_bar(lo_idx, "Low-Risk Shipment Explanation", "shap_local_low_risk.png")

    return {
        "importance_df": imp_df,
        "high_risk_meta": val_meta.iloc[hi_idx].to_dict(),
        "high_risk_prob": float(val_probs[hi_idx]),
        "high_risk_explanation": hi_exp,
        "low_risk_meta": val_meta.iloc[lo_idx].to_dict(),
        "low_risk_prob": float(val_probs[lo_idx]),
        "low_risk_explanation": lo_exp,
        "figures": [p_global, p_summary, p_hi, p_lo],
    }
