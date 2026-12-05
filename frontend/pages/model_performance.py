"""Model Performance & Technical Evaluation page for Hackathon Judges (Phase 12.9)."""

from __future__ import annotations

from pathlib import Path
import pandas as pd
import streamlit as st

from frontend.api_client import api_request

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def render_model_performance(token: str) -> None:
    st.header("Model Performance & Evaluation Summary")
    st.caption("Metrics loaded directly from saved evaluation artifacts (`models/model_metadata.json` and `reports/`).")

    info = api_request("GET", "/model-info", token=token)
    meta = info["metadata"]
    pm = meta["predictive_model"]
    am = meta["anomaly_model"]

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Selected Predictive Model", pm["model_name"])
    c2.metric("Alert Threshold", f"{pm['threshold'] * 100:.0f}%")
    c3.metric("Test F1 / Preventive F1", f"{pm['test_obs_metrics']['f1']:.3f} / {pm['test_preventive_metrics']['f1']:.3f}")
    c4.metric("Test Episodes <=30m", f"{pm['test_incident_metrics']['predicted_episodes_within_30m']}/{pm['test_incident_metrics']['actual_excursion_episodes']}")

    st.subheader("Predictive Model Validation Comparison")
    comp_df = pd.DataFrame(info["model_comparison"])
    if not comp_df.empty:
        st.dataframe(comp_df, use_container_width=True, hide_index=True)

    st.subheader("Anomaly Detection Performance (Real Held-Out Data vs. Synthetic Tests)")
    st.json(
        {
            "selected_anomaly_model": am["selected_candidate"],
            "validation_real_data": am["val_detail"],
            "held_out_test_real_data": am["test_detail"],
        }
    )

    st.warning(
        "Known Limitations: (1) Zero historical lower-temperature excursions exist in the dataset, so lower-bound warnings rely on the physical trend guardrail rather than ML probabilities; "
        "(2) The validation and held-out test partitions each contain 7 independent shipments (2 excursion episodes each), so near-perfect metrics reflect this benchmark dataset rather than universal generalization."
    )

    figs_dir = PROJECT_ROOT / "reports" / "figures"
    for fname, cap in [
        ("roc_pr_curves.png", "Validation ROC & Precision-Recall Curves"),
        ("reliability_diagram.png", "Probability Calibration Reliability Diagram"),
        ("confusion_matrices.png", "Validation & Held-Out Test Confusion Matrices"),
        ("shap_global_importance.png", "Global SHAP Feature Importance"),
    ]:
        p = figs_dir / fname
        if p.exists():
            st.image(str(p), caption=cap, use_container_width=True)
