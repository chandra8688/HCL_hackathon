"""Reproducible end-to-end runner for Phases 1, 2, and 3."""

from __future__ import annotations

from src.data_split import run_phase3_pipeline
from src.data_understanding import run_phase1_eda
from src.incident_processing import run_incident_processing
from src.preprocessing import run_telemetry_preprocessing


def main() -> None:
    print("=== Running Phase 1: Data Understanding & EDA ===")
    p1 = run_phase1_eda()
    print(f"Report: {p1['report_path']} | Figures: {len(p1['figures'])}")

    print("\n=== Running Phase 2 (Pipeline A): Telemetry Preprocessing & Integration ===")
    p2_tel = run_telemetry_preprocessing()
    print(f"Integrated Telemetry: {p2_tel['integrated'].shape} | Match rate (S1): {p2_tel['integration_stats']['calibrated_s1_match_rate_pct']}%")

    print("\n=== Running Phase 2 (Pipeline B): Historical Incident Processing ===")
    p2_inc = run_incident_processing(p2_tel["integrated"], p2_tel["mapping"])
    print(f"Reconciled Incidents: {p2_inc['reconciled_incidents'].shape}")

    print("\n=== Running Phase 3: Feature Engineering, Labeling & Leakage-Safe Splitting ===")
    p3 = run_phase3_pipeline()
    print(f"Model 1 (Predictive): {p3['model1_full'].shape}")
    print(f"Model 2 (Anomaly): {p3['model2_full'].shape}")
    print(f"Anomaly Eval Ref: {p3['anomaly_eval'].shape}")
    print(f"Leakage Validation Passed: {p3['leakage']['checks']['all_passed']}")


if __name__ == "__main__":
    main()
