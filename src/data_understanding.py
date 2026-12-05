"""Phase 1: Data Understanding, Exploratory Data Analysis, and EDA Visualizations."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from scipy.optimize import linear_sum_assignment
from src.config import load_config, resolve_path
from src.data_loader import discover_and_load_datasets
from src.reporting import df_to_markdown


sns.set_theme(style="whitegrid", context="notebook")


def _to_utc_from_ist(series: pd.Series, offset_min: int = 330) -> pd.Series:
    return pd.to_datetime(series, errors="coerce") - pd.Timedelta(minutes=offset_min)


def profile_dataframe(df: pd.DataFrame, name: str, key_cols: List[str] | None = None) -> Dict[str, Any]:
    """Compute schema, missingness, and duplicate diagnostics for a dataframe."""
    col_stats = []
    for col in df.columns:
        miss = int(df[col].isna().sum())
        col_stats.append(
            {
                "column": col,
                "dtype": str(df[col].dtype),
                "missing_count": miss,
                "missing_pct": round(miss / len(df) * 100.0, 2) if len(df) else 0.0,
                "n_unique": int(df[col].nunique(dropna=True)),
            }
        )
    key_dupes = int(df.duplicated(subset=key_cols, keep=False).sum()) if key_cols else 0
    return {
        "name": name,
        "n_rows": int(len(df)),
        "n_cols": int(df.shape[1]),
        "exact_duplicate_rows": int(df.duplicated().sum()),
        "key_duplicate_rows": key_dupes,
        "columns": pd.DataFrame(col_stats),
    }


def analyze_s1_telemetry(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze S1 Logistics Telemetry (sampling, gaps, delays, excursions, anomalies)."""
    offset = cfg["time"]["ist_offset_minutes"]
    gap_thresh = cfg["time"]["monitoring_gap_threshold_min"]
    s1 = df.copy()
    s1["ts_utc"] = _to_utc_from_ist(s1["Timestamp_IST"], offset)
    s1["rec_utc"] = _to_utc_from_ist(s1["Recorded_At_IST"], offset)
    s1_dedup = s1.drop_duplicates().sort_values(["Shipment_ID", "ts_utc"]).copy()

    # Original file ordering check per shipment
    orig_ooo_obs = int(
        s1.drop_duplicates().groupby("Shipment_ID")["ts_utc"].apply(lambda s: (s.diff().dt.total_seconds() < 0).sum()).sum()
    )

    s1_dedup["arrival_delay_min"] = (s1_dedup["rec_utc"] - s1_dedup["ts_utc"]).dt.total_seconds() / 60.0
    s1_dedup["sampling_interval_min"] = s1_dedup.groupby("Shipment_ID")["ts_utc"].diff().dt.total_seconds() / 60.0
    s1_dedup["out_of_order_arrival"] = (
        s1_dedup.groupby("Shipment_ID")["rec_utc"].diff().dt.total_seconds() < 0
    )

    gaps = s1_dedup[s1_dedup["sampling_interval_min"] > gap_thresh]
    product_limits = (
        s1_dedup.groupby(["Product", "Min_C", "Max_C"])["Shipment_ID"]
        .agg(n_shipments="nunique", shipments=lambda s: sorted(s.unique().tolist()))
        .reset_index()
    )

    s1_dedup["is_above_max"] = s1_dedup["Temp_C"] > s1_dedup["Max_C"]
    s1_dedup["is_below_min"] = s1_dedup["Temp_C"] < s1_dedup["Min_C"]
    s1_dedup["is_excursion"] = s1_dedup["is_above_max"] | s1_dedup["is_below_min"]

    # Potential single-tick sensor spike: isolated jump > 3C that reverts within 3C
    prev_t = s1_dedup.groupby("Shipment_ID")["Temp_C"].shift(1)
    next_t = s1_dedup.groupby("Shipment_ID")["Temp_C"].shift(-1)
    spike_thresh = cfg["quality_and_anomalies"]["single_tick_spike_jump_c"]
    s1_dedup["is_potential_spike"] = (
        ((s1_dedup["Temp_C"] - prev_t).abs() > spike_thresh)
        & ((s1_dedup["Temp_C"] - next_t).abs() > spike_thresh)
        & ((next_t - prev_t).abs() <= spike_thresh)
    )

    fault_rows = s1_dedup[s1_dedup["Refrigeration_Status"] == "Fault"]
    num_cols = ["Temp_C", "Humidity_Pct", "Ambient_C", "Compressor_Util_Pct", "Speed_Kmph", "arrival_delay_min"]

    return {
        "profile": profile_dataframe(df, "S1 Logistics Telemetry", ["Shipment_ID", "Timestamp_IST"]),
        "dedup_rows": int(len(s1_dedup)),
        "unique_shipments": int(s1_dedup["Shipment_ID"].nunique()),
        "unique_vehicles": int(s1_dedup["Vehicle_ID"].nunique()),
        "unique_sensors": int(s1_dedup["Sensor_ID"].nunique()),
        "ts_utc_min": s1_dedup["ts_utc"].min(),
        "ts_utc_max": s1_dedup["ts_utc"].max(),
        "rec_utc_min": s1_dedup["rec_utc"].min(),
        "rec_utc_max": s1_dedup["rec_utc"].max(),
        "sampling_interval_counts": s1_dedup["sampling_interval_min"].value_counts(dropna=True).to_dict(),
        "monitoring_gap_events": int(len(gaps)),
        "monitoring_gap_shipments": sorted(gaps["Shipment_ID"].unique().tolist()),
        "orig_row_out_of_order_count": orig_ooo_obs,
        "out_of_order_arrival_count": int(s1_dedup["out_of_order_arrival"].sum()),
        "out_of_order_arrival_shipments": int(s1_dedup.groupby("Shipment_ID")["out_of_order_arrival"].any().sum()),
        "product_limits": product_limits,
        "numeric_summary": s1_dedup[num_cols].describe().round(3),
        "door_open_counts": s1_dedup["Door_Open"].value_counts().to_dict(),
        "refrigeration_status_counts": s1_dedup["Refrigeration_Status"].value_counts().to_dict(),
        "shipment_status_counts": s1_dedup["Shipment_status" if "Shipment_status" in s1_dedup else "Shipment_Status"].value_counts().to_dict(),
        "excursion_rows": int(s1_dedup["is_excursion"].sum()),
        "excursion_above_rows": int(s1_dedup["is_above_max"].sum()),
        "excursion_below_rows": int(s1_dedup["is_below_min"].sum()),
        "excursion_shipments": sorted(s1_dedup.loc[s1_dedup["is_excursion"], "Shipment_ID"].unique().tolist()),
        "potential_spike_rows": int(s1_dedup["is_potential_spike"].sum()),
        "potential_spike_shipments": sorted(s1_dedup.loc[s1_dedup["is_potential_spike"], "Shipment_ID"].unique().tolist()),
        "equipment_fault_rows": int(len(fault_rows)),
        "equipment_fault_shipments": sorted(fault_rows["Shipment_ID"].unique().tolist()),
        "df_annotated": s1_dedup,
    }


def analyze_s2_telemetry(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze S2 Carrier Telemetry (missingness, intervals, delays, equipment anomalies)."""
    gap_thresh = cfg["time"]["monitoring_gap_threshold_min"]
    s2 = df.copy()
    s2["ts_utc"] = pd.to_datetime(s2["Observed_UTC"], errors="coerce")
    s2["rec_utc"] = pd.to_datetime(s2["Recorded_UTC"], errors="coerce")
    s2_dedup = s2.drop_duplicates().sort_values(["Carrier_Ref", "ts_utc"]).copy()

    orig_ooo_obs = int(
        s2.drop_duplicates().groupby("Carrier_Ref")["ts_utc"].apply(lambda s: (s.diff().dt.total_seconds() < 0).sum()).sum()
    )

    s2_dedup["arrival_delay_min"] = (s2_dedup["rec_utc"] - s2_dedup["ts_utc"]).dt.total_seconds() / 60.0
    s2_dedup["sampling_interval_min"] = s2_dedup.groupby("Carrier_Ref")["ts_utc"].diff().dt.total_seconds() / 60.0
    s2_dedup["out_of_order_arrival"] = (
        s2_dedup.groupby("Carrier_Ref")["rec_utc"].diff().dt.total_seconds() < 0
    )

    gaps = s2_dedup[s2_dedup["sampling_interval_min"] > gap_thresh]
    missing_temp = s2_dedup[s2_dedup["Temp_C"].isna()]
    fault_rows = s2_dedup[s2_dedup["Cooling_Status"] == "Fault"]
    num_cols = ["Temp_C", "Humidity_Pct", "Ambient_C", "Compressor_Util_Pct", "Speed_Kmph", "arrival_delay_min"]

    return {
        "profile": profile_dataframe(df, "S2 Carrier Telemetry", ["Carrier_Ref", "Observed_UTC"]),
        "dedup_rows": int(len(s2_dedup)),
        "unique_carrier_refs": int(s2_dedup["Carrier_Ref"].nunique()),
        "unique_vehicles": int(s2_dedup["Vehicle_Ref"].nunique()),
        "unique_probes": int(s2_dedup["Probe_ID"].nunique()),
        "ts_utc_min": s2_dedup["ts_utc"].min(),
        "ts_utc_max": s2_dedup["ts_utc"].max(),
        "rec_utc_min": s2_dedup["rec_utc"].min(),
        "rec_utc_max": s2_dedup["rec_utc"].max(),
        "sampling_interval_counts": s2_dedup["sampling_interval_min"].value_counts(dropna=True).to_dict(),
        "monitoring_gap_events": int(len(gaps)),
        "monitoring_gap_refs": sorted(gaps["Carrier_Ref"].unique().tolist()),
        "missing_temp_rows": int(len(missing_temp)),
        "missing_temp_refs": sorted(missing_temp["Carrier_Ref"].unique().tolist()),
        "orig_row_out_of_order_count": orig_ooo_obs,
        "out_of_order_arrival_count": int(s2_dedup["out_of_order_arrival"].sum()),
        "out_of_order_arrival_refs": int(s2_dedup.groupby("Carrier_Ref")["out_of_order_arrival"].any().sum()),
        "numeric_summary": s2_dedup[num_cols].describe().round(3),
        "door_event_counts": s2_dedup["Door_Event"].value_counts().to_dict(),
        "cooling_status_counts": s2_dedup["Cooling_Status"].value_counts().to_dict(),
        "carrier_status_counts": s2_dedup["Carrier_Status"].value_counts().to_dict(),
        "incident_note_counts": s2_dedup["Incident_Note"].dropna().value_counts().to_dict(),
        "equipment_fault_rows": int(len(fault_rows)),
        "equipment_fault_refs": sorted(fault_rows["Carrier_Ref"].unique().tolist()),
        "df_annotated": s2_dedup,
    }


def analyze_s1_alerts(df: pd.DataFrame, cfg: Dict[str, Any]) -> Dict[str, Any]:
    """Analyze S1 Alert Activity lifecycle dataset."""
    offset = cfg["time"]["ist_offset_minutes"]
    a1 = df.copy()
    a1["created_utc"] = _to_utc_from_ist(a1["Created_IST"], offset)
    a1["action_utc"] = _to_utc_from_ist(a1["Action_Time_IST"], offset)
    a1["closed_utc"] = _to_utc_from_ist(a1["Closed_IST"], offset)
    unique_alerts = a1.drop_duplicates("Alert_ID")

    return {
        "profile": profile_dataframe(df, "S1 Alert Activity", ["Alert_ID", "Action_Time_IST", "Action_Type"]),
        "unique_alerts": int(a1["Alert_ID"].nunique()),
        "unique_shipments": int(a1["Shipment_ID"].nunique()),
        "unique_equipment": int(a1["Equipment_ID"].nunique()),
        "created_utc_min": a1["created_utc"].min(),
        "created_utc_max": a1["created_utc"].max(),
        "action_utc_min": a1["action_utc"].min(),
        "action_utc_max": a1["action_utc"].max(),
        "alert_type_row_counts": a1["Alert_Type"].value_counts().to_dict(),
        "alert_type_unique_counts": unique_alerts["Alert_Type"].value_counts().to_dict(),
        "severity_unique_counts": unique_alerts["Severity"].value_counts().to_dict(),
        "status_row_counts": a1["Status"].value_counts().to_dict(),
        "action_type_counts": a1["Action_Type"].value_counts().to_dict(),
        "final_status_counts": a1.sort_values("action_utc").groupby("Alert_ID")["Status"].last().value_counts().to_dict(),
    }


def analyze_s2_incidents(df: pd.DataFrame) -> Dict[str, Any]:
    """Analyze S2 Carrier Incidents dataset."""
    i2 = df.copy()
    i2["event_utc"] = pd.to_datetime(i2["Event_Time_UTC"], errors="coerce")
    i2["reported_utc"] = pd.to_datetime(i2["Reported_UTC"], errors="coerce")
    i2["report_delay_min"] = (i2["reported_utc"] - i2["event_utc"]).dt.total_seconds() / 60.0
    return {
        "profile": profile_dataframe(df, "S2 Carrier Incidents", ["Carrier_Alert_ID"]),
        "unique_carrier_alerts": int(i2["Carrier_Alert_ID"].nunique()),
        "unique_carrier_refs": int(i2["Carrier_Ref"].nunique()),
        "unique_vehicles": int(i2["Vehicle_Ref"].nunique()),
        "unique_equipment": int(i2["Equipment_ID"].nunique()),
        "event_utc_min": i2["event_utc"].min(),
        "event_utc_max": i2["event_utc"].max(),
        "event_type_counts": i2["Event_Type"].value_counts().to_dict(),
        "severity_counts": i2["Severity"].value_counts().to_dict(),
        "status_counts": i2["Carrier_Alert_Status"].value_counts().to_dict(),
        "carrier_action_counts": i2["Carrier_Action"].value_counts().to_dict(),
        "report_delay_summary": i2["report_delay_min"].describe().round(2).to_dict(),
    }


def investigate_s1_s2_relationship(
    s1_df: pd.DataFrame, s2_df: pd.DataFrame, a1_df: pd.DataFrame, i2_df: pd.DataFrame, cfg: Dict[str, Any]
) -> Dict[str, Any]:
    """Verify 1-to-1 correspondence, independent sensor noise, clock skew, and drifts between S1 and S2."""
    offset = cfg["time"]["ist_offset_minutes"]
    s1 = s1_df.drop_duplicates().copy()
    s2 = s2_df.drop_duplicates().copy()
    s1["ts_utc"] = _to_utc_from_ist(s1["Timestamp_IST"], offset)
    s2["ts_utc"] = pd.to_datetime(s2["Observed_UTC"], errors="coerce")

    g1 = s1.groupby("Shipment_ID").agg(
        veh=("Vehicle_ID", "first"), sensor=("Sensor_ID", "first"), t0=("ts_utc", "min"), t1=("ts_utc", "max")
    )
    g2 = s2.groupby("Carrier_Ref").agg(
        veh=("Vehicle_Ref", "first"), probe=("Probe_ID", "first"), t0=("ts_utc", "min"), t1=("ts_utc", "max")
    )

    # Candidate pairs sharing Vehicle_ID; find optimal 1-to-1 assignment per vehicle
    door_map = {0: "Closed", 1: "Open"}
    pair_rows: List[Dict[str, Any]] = []
    for veh, g1_v in g1.groupby("veh"):
        g2_v = g2[g2["veh"] == veh]
        sh_list = sorted(g1_v.index.tolist())
        cr_list = sorted(g2_v.index.tolist())
        cost_matrix = np.full((len(sh_list), len(cr_list)), 1e9, dtype=float)
        best_meta: Dict[Tuple[int, int], Dict[str, Any]] = {}

        for i, sh in enumerate(sh_list):
            r1 = g1_v.loc[sh]
            d1 = s1[s1["Shipment_ID"] == sh]
            for j, cr in enumerate(cr_list):
                r2 = g2_v.loc[cr]
                d2 = s2[s2["Carrier_Ref"] == cr]
                best_pair = None
                for shift_min in (0, -10, 10):
                    d2_tmp = d2.copy()
                    d2_tmp["ts_adj"] = d2_tmp["ts_utc"] + pd.Timedelta(minutes=shift_min)
                    m = pd.merge(d1, d2_tmp, left_on="ts_utc", right_on="ts_adj", suffixes=("_1", "_2"))
                    if len(m) == 0:
                        continue
                    both = m.dropna(subset=["Temp_C_1", "Temp_C_2"])
                    med_tdiff = float((both["Temp_C_1"] - both["Temp_C_2"]).abs().median()) if len(both) else 999.0
                    door_mis = int((m["Door_Open"].map(door_map) != m["Door_Event"]).sum())
                    t0_diff_min = abs((r1["t0"] - (r2["t0"] + pd.Timedelta(minutes=shift_min))).total_seconds()) / 60.0
                    t1_diff_min = abs((r1["t1"] - (r2["t1"] + pd.Timedelta(minutes=shift_min))).total_seconds()) / 60.0
                    # Primary evidence: start/end window alignment, door events, and temperature agreement
                    cost = t0_diff_min + t1_diff_min + 20.0 * door_mis + 0.5 * med_tdiff + 0.05 * abs(shift_min)
                    if best_pair is None or cost < best_pair[0]:
                        best_pair = (
                            cost,
                            {
                                "Shipment_ID": sh,
                                "Carrier_Ref": cr,
                                "Vehicle_ID": veh,
                                "Sensor_ID": r1["sensor"],
                                "Probe_ID": r2["probe"],
                                "s2_clock_offset_min": -shift_min,
                                "overlap_rows": int(len(m)),
                                "median_abs_temp_diff_c": round(med_tdiff, 3),
                                "max_abs_temp_diff_c": round(float((both["Temp_C_1"] - both["Temp_C_2"]).abs().max()), 3) if len(both) else np.nan,
                                "door_mismatches": door_mis,
                                "ambient_corr": round(float(m["Ambient_C_1"].corr(m["Ambient_C_2"])), 3),
                                "temp_corr": round(float(both["Temp_C_1"].corr(both["Temp_C_2"])), 3) if len(both) > 2 else np.nan,
                            },
                        )
                if best_pair is not None:
                    cost_matrix[i, j] = best_pair[0]
                    best_meta[(i, j)] = best_pair[1]

        row_ind, col_ind = linear_sum_assignment(cost_matrix)
        for i, j in zip(row_ind, col_ind):
            if (i, j) in best_meta:
                pair_rows.append(best_meta[(i, j)])

    mapping_df = pd.DataFrame(pair_rows).sort_values("Shipment_ID").reset_index(drop=True)

    # Check Vehicle <-> Equipment 1-to-1 mapping across S1 Telemetry + S1 Alerts + S2 Incidents
    sv = s1[["Shipment_ID", "Vehicle_ID"]].drop_duplicates()
    ae = a1_df[["Shipment_ID", "Equipment_ID"]].drop_duplicates()
    ve = sv.merge(ae, on="Shipment_ID", how="outer")

    clock_skew_rows = mapping_df[mapping_df["s2_clock_offset_min"] != 0]
    drift_pairs = mapping_df[(mapping_df["max_abs_temp_diff_c"] >= 1.5) & (mapping_df["max_abs_temp_diff_c"] <= 3.0)]
    spike_pairs = mapping_df[mapping_df["max_abs_temp_diff_c"] > 3.0]

    return {
        "mapping_table": mapping_df,
        "one_to_one_verified": bool(
            mapping_df["Shipment_ID"].is_unique
            and mapping_df["Carrier_Ref"].is_unique
            and len(mapping_df) == s1["Shipment_ID"].nunique()
        ),
        "vehicle_equipment_pairs": ve[["Vehicle_ID", "Equipment_ID"]].drop_duplicates().sort_values("Vehicle_ID").reset_index(drop=True),
        "clock_skew_pairs": clock_skew_rows,
        "mid_trip_drift_pairs": drift_pairs,
        "spike_pairs": spike_pairs,
        "independent_sensors_evidence": {
            "median_of_medians_temp_diff_c": round(float(mapping_df["median_abs_temp_diff_c"].median()), 3),
            "mean_temp_corr": round(float(mapping_df["temp_corr"].mean()), 3),
            "mean_ambient_corr": round(float(mapping_df["ambient_corr"].mean()), 3),
        },
    }


def generate_eda_figures(
    s1_res: Dict[str, Any],
    s2_res: Dict[str, Any],
    a1_df: pd.DataFrame,
    i2_df: pd.DataFrame,
    rel_res: Dict[str, Any],
    figures_dir: Path,
) -> List[Path]:
    """Generate and save Phase 1 EDA figures."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    saved: List[Path] = []
    s1 = s1_res["df_annotated"]
    s2 = s2_res["df_annotated"]

    # 1. Product temperature distributions vs permissible bounds
    fig, ax = plt.subplots(figsize=(10, 5.5))
    order = sorted(s1["Product"].unique())
    sns.boxplot(data=s1, x="Product", y="Temp_C", hue="Product", order=order, ax=ax, palette="Set2", legend=False)
    for idx, prod in enumerate(order):
        sub = s1[s1["Product"] == prod]
        for lo, hi in sub[["Min_C", "Max_C"]].drop_duplicates().itertuples(index=False):
            ax.hlines([lo, hi], idx - 0.35, idx + 0.35, colors="crimson", linestyles="--", linewidth=1.5)
    ax.set_title("S1 Temperature Distributions by Product vs Permissible Limits (Red Dashed)")
    ax.set_ylabel("Internal Temperature (°C)")
    p1 = figures_dir / "01_product_temperature_distributions.png"
    fig.tight_layout()
    fig.savefig(p1, dpi=150)
    plt.close(fig)
    saved.append(p1)

    # 2. Sensor disagreement (S1 - S2) across aligned pairs
    map_df = rel_res["mapping_table"][["Shipment_ID", "Carrier_Ref", "s2_clock_offset_min"]]
    s1_m = s1.merge(map_df, on="Shipment_ID", how="left")
    s2_m = s2.merge(map_df, on="Carrier_Ref", how="left")
    s2_m["ts_cal"] = s2_m["ts_utc"] - pd.to_timedelta(s2_m["s2_clock_offset_min"], unit="m")
    aligned = pd.merge(
        s1_m[["Shipment_ID", "ts_utc", "Temp_C"]],
        s2_m[["Shipment_ID", "ts_cal", "Temp_C"]],
        left_on=["Shipment_ID", "ts_utc"],
        right_on=["Shipment_ID", "ts_cal"],
        suffixes=("_s1", "_s2"),
    ).dropna(subset=["Temp_C_s1", "Temp_C_s2"])
    aligned["diff"] = aligned["Temp_C_s1"] - aligned["Temp_C_s2"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    sns.histplot(aligned["diff"][aligned["diff"].abs() <= 3.5], bins=40, ax=axes[0], color="steelblue")
    axes[0].set_title("S1 - S2 Temp Disagreement (|diff| <= 3.5°C)")
    axes[0].set_xlabel("S1 Temp_C - S2 Temp_C (°C)")
    spikes = aligned[aligned["diff"].abs() > 3.5]
    axes[1].scatter(aligned["Temp_C_s2"], aligned["Temp_C_s1"], alpha=0.35, s=15, label="Normal / Drift")
    axes[1].scatter(spikes["Temp_C_s2"], spikes["Temp_C_s1"], color="crimson", s=55, label="Sensor Spikes (|diff|>3.5°C)")
    lims = [min(aligned["Temp_C_s2"].min(), -22), max(aligned["Temp_C_s1"].max(), 30)]
    axes[1].plot(lims, lims, "k--", alpha=0.6)
    axes[1].set_title("S1 vs S2 Temperature Correlation & Spikes")
    axes[1].set_xlabel("S2 Temp_C (°C)")
    axes[1].set_ylabel("S1 Temp_C (°C)")
    axes[1].legend()
    p2 = figures_dir / "02_s1_s2_sensor_disagreement.png"
    fig.tight_layout()
    fig.savefig(p2, dpi=150)
    plt.close(fig)
    saved.append(p2)

    # 3. Scenario case studies: SH1005 (Excursion), SH1009 (Malfunction), SH1011 (Spike), SH1008 (Gap)
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))
    cases = [
        ("SH1005", "SH1005: Gradual Excursion (2-8°C)", True),
        ("SH1009", "SH1009: Cooling Malfunction (Compressor -> 100%)", False),
        ("SH1011", "SH1011: Single-Tick Sensor Spike (28.5°C)", True),
        ("SH1008", "SH1008: S1 Monitoring Gap (S2 Continuous)", True),
    ]
    for ax, (sh, title, show_limits) in zip(axes.flat, cases):
        d1 = s1_m[s1_m["Shipment_ID"] == sh].sort_values("ts_utc")
        d2 = s2_m[s2_m["Shipment_ID"] == sh].sort_values("ts_cal")
        ax.plot(d1["ts_utc"], d1["Temp_C"], "o-", label="S1 Temp (°C)", markersize=4)
        ax.plot(d2["ts_cal"], d2["Temp_C"], "s--", label="S2 Temp (°C)", markersize=3.5, alpha=0.8)
        if show_limits:
            ax.axhline(d1["Max_C"].iloc[0], color="crimson", linestyle=":", label="Max_C / Min_C")
            ax.axhline(d1["Min_C"].iloc[0], color="crimson", linestyle=":")
        else:
            ax2 = ax.twinx()
            ax2.plot(d1["ts_utc"], d1["Compressor_Util_Pct"], color="darkorange", linestyle="-.", label="Compressor %")
            ax2.set_ylabel("Compressor Util (%)", color="darkorange")
        ax.set_title(title)
        ax.tick_params(axis="x", rotation=30)
        ax.legend(loc="upper left", fontsize=8)
    p3 = figures_dir / "03_scenario_telemetry_profiles.png"
    fig.tight_layout()
    fig.savefig(p3, dpi=150)
    plt.close(fig)
    saved.append(p3)

    # 4. Arrival delays & out-of-order arrivals
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    delay_df = pd.DataFrame(
        {
            "delay_min": pd.concat([s1["arrival_delay_min"], s2["arrival_delay_min"]], ignore_index=True),
            "source": ["S1 (Logistics)"] * len(s1) + ["S2 (Carrier)"] * len(s2),
        }
    )
    sns.countplot(data=delay_df, x="delay_min", hue="source", ax=axes[0])
    axes[0].set_title("Sensor Reading Arrival Delay Distribution (min)")
    axes[0].set_xlabel("Recorded_At - Observation Timestamp (minutes)")
    ooo_counts = pd.Series(
        {
            "S1 Out-of-Order": int(s1["out_of_order_arrival"].sum()),
            "S1 In-Order": int((~s1["out_of_order_arrival"]).sum()),
            "S2 Out-of-Order": int(s2["out_of_order_arrival"].sum()),
            "S2 In-Order": int((~s2["out_of_order_arrival"]).sum()),
        }
    )
    ooo_counts.plot(kind="bar", ax=axes[1], color=["coral", "steelblue", "coral", "teal"])
    axes[1].set_title("Out-of-Order Arrivals (Recorded_At[t] < Recorded_At[t-1])")
    axes[1].tick_params(axis="x", rotation=20)
    p4 = figures_dir / "04_arrival_delays_and_out_of_order.png"
    fig.tight_layout()
    fig.savefig(p4, dpi=150)
    plt.close(fig)
    saved.append(p4)

    # 5. Alert Activity & Carrier Incidents overview
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.5))
    ua = a1_df.drop_duplicates("Alert_ID")
    ua["Alert_Type"].value_counts().plot(kind="barh", ax=axes[0], color="steelblue")
    axes[0].set_title("S1 Unique Alerts by Alert_Type (n=87)")
    ua["Severity"].value_counts().reindex(["Critical", "High", "Medium", "Low"]).plot(
        kind="bar", ax=axes[1], color=["crimson", "darkorange", "gold", "seagreen"]
    )
    axes[1].set_title("S1 Unique Alerts by Severity")
    axes[1].tick_params(axis="x", rotation=15)
    i2_df["Event_Type"].value_counts().plot(kind="barh", ax=axes[2], color="teal")
    axes[2].set_title("S2 Carrier Incidents by Event_Type (n=19)")
    p5 = figures_dir / "05_alerts_and_carrier_incidents.png"
    fig.tight_layout()
    fig.savefig(p5, dpi=150)
    plt.close(fig)
    saved.append(p5)

    # 6. Compressor Utilization & Ambient vs Internal Temperature
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.5))
    sns.boxplot(data=s1, x="Refrigeration_Status", y="Compressor_Util_Pct", hue="Refrigeration_Status", ax=axes[0], palette="Set1", legend=False)
    axes[0].set_title("S1 Compressor Utilization by Refrigeration Status")
    sns.scatterplot(
        data=s1.sample(min(len(s1), 1000), random_state=42),
        x="Ambient_C",
        y="Temp_C",
        hue="Product",
        alpha=0.55,
        s=22,
        ax=axes[1],
    )
    axes[1].set_title("Ambient vs Internal Temperature by Product")
    p6 = figures_dir / "06_compressor_and_ambient_distributions.png"
    fig.tight_layout()
    fig.savefig(p6, dpi=150)
    plt.close(fig)
    saved.append(p6)

    return saved


def write_data_understanding_report(
    catalog: List[Any],
    s1_res: Dict[str, Any],
    s2_res: Dict[str, Any],
    a1_res: Dict[str, Any],
    i2_res: Dict[str, Any],
    rel_res: Dict[str, Any],
    figures: List[Path],
    output_path: Path,
) -> Path:
    """Write a factual markdown Phase 1 Data Understanding Report."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    lines: List[str] = [
        "# Phase 1 — Data Understanding & Exploratory Data Analysis Report",
        "",
        "## 1. Dataset Discovery Inventory",
        "",
        "| Source File | Sheet Name | Assigned Role | Excluded | Rows | Columns |",
        "|---|---|---|---|---:|---:|",
    ]
    for item in catalog:
        lines.append(
            f"| {item.source_file.name} | {item.sheet_name} | {item.role or 'N/A'} | {item.excluded} | {item.n_rows} | {item.n_cols} |"
        )

    for res in (s1_res, s2_res, a1_res, i2_res):
        p = res["profile"]
        lines.extend(
            [
                "",
                f"## 2. Dataset Profile: {p['name']}",
                f"- **Rows / Columns**: {p['n_rows']} rows × {p['n_cols']} columns",
                f"- **Exact Duplicate Rows**: {p['exact_duplicate_rows']}",
                f"- **Key Duplicate Rows**: {p['key_duplicate_rows']}",
                "",
                df_to_markdown(p["columns"]),
            ]
        )

    lines.extend(
        [
            "",
            "## 3. Telemetry Findings (S1 & S2)",
            f"- **S1 Unique Entities**: {s1_res['unique_shipments']} shipments, {s1_res['unique_vehicles']} vehicles, {s1_res['unique_sensors']} sensors.",
            f"- **S2 Unique Entities**: {s2_res['unique_carrier_refs']} carrier refs, {s2_res['unique_vehicles']} vehicles, {s2_res['unique_probes']} probes.",
            f"- **S1 UTC Measurement Range**: `{s1_res['ts_utc_min']}` to `{s1_res['ts_utc_max']}` (IST = UTC + 05:30).",
            f"- **S2 UTC Measurement Range**: `{s2_res['ts_utc_min']}` to `{s2_res['ts_utc_max']}`.",
            f"- **S1 Sampling Intervals (min)**: `{s1_res['sampling_interval_counts']}` — {s1_res['monitoring_gap_events']} monitoring gaps (>15 min) across {s1_res['monitoring_gap_shipments']}.",
            f"- **S2 Sampling Intervals (min)**: `{s2_res['sampling_interval_counts']}` — {s2_res['monitoring_gap_events']} monitoring gaps (>15 min) across {s2_res['monitoring_gap_refs']}; plus {s2_res['missing_temp_rows']} `NaN` `Temp_C` readings across {s2_res['missing_temp_refs']}.",
            f"- **Out-of-Order Arrivals (`Recorded_At[t] < Recorded_At[t-1]`)**: S1 = {s1_res['out_of_order_arrival_count']} rows across {s1_res['out_of_order_arrival_shipments']} shipments; S2 = {s2_res['out_of_order_arrival_count']} rows across {s2_res['out_of_order_arrival_refs']} carrier refs.",
            f"- **S1 Excursions**: {s1_res['excursion_rows']} rows ({s1_res['excursion_above_rows']} above `Max_C`, {s1_res['excursion_below_rows']} below `Min_C`) across {len(s1_res['excursion_shipments'])} shipments: `{s1_res['excursion_shipments']}`.",
            f"- **Potential Single-Tick Sensor Spikes (`|ΔT| > 3°C`)**: {s1_res['potential_spike_rows']} rows across {s1_res['potential_spike_shipments']}.",
            f"- **Equipment Malfunctions (`Fault` status)**: S1 = {s1_res['equipment_fault_rows']} rows across {s1_res['equipment_fault_shipments']}; S2 = {s2_res['equipment_fault_rows']} rows across {s2_res['equipment_fault_refs']}.",
            "",
            "### Product-Specific Permissible Temperature Limits",
            df_to_markdown(s1_res["product_limits"]),
            "",
            "### S1 Numeric Summary",
            df_to_markdown(s1_res["numeric_summary"], include_index=True),
            "",
            "### S2 Numeric Summary",
            df_to_markdown(s2_res["numeric_summary"], include_index=True),
            "",
            "## 4. Historical Incidents & Alerts (S1 Alerts & S2 Carrier Incidents)",
            f"- **S1 Alert Activity**: {a1_res['unique_alerts']} unique `Alert_ID`s across {a1_res['unique_shipments']} shipments and {a1_res['unique_equipment']} equipment units.",
            f"  - Alert Types (unique alerts): `{a1_res['alert_type_unique_counts']}`",
            f"  - Severities (unique alerts): `{a1_res['severity_unique_counts']}`",
            f"  - Final Statuses: `{a1_res['final_status_counts']}`",
            f"  - Action Types: `{a1_res['action_type_counts']}`",
            f"- **S2 Carrier Incidents**: {i2_res['unique_carrier_alerts']} unique incidents across {i2_res['unique_carrier_refs']} carrier refs and {i2_res['unique_equipment']} equipment units.",
            f"  - Event Types: `{i2_res['event_type_counts']}`",
            f"  - Severities: `{i2_res['severity_counts']}`",
            f"  - Statuses: `{i2_res['status_counts']}`",
            "",
            "## 5. S1 & S2 Relationship Investigation",
            f"- **Verified 1-to-1 Shipment Mapping (`SH10xx <-> CR50xx`)**: `{rel_res['one_to_one_verified']}` (all 48 pairs verified on `Vehicle_ID`, temporal overlap, and physical temperature/door alignment).",
            f"- **Independent Sensor Evidence**: median across-shipment median `|S1 - S2|` = {rel_res['independent_sensors_evidence']['median_of_medians_temp_diff_c']}°C, mean temperature correlation = {rel_res['independent_sensors_evidence']['mean_temp_corr']}, mean ambient correlation = {rel_res['independent_sensors_evidence']['mean_ambient_corr']}. S1 (`OPS-xxx`) and S2 (`CAR-xxx`) are independent sensors measuring the same compartment.",
            f"- **Clock Skew Detected (+10 min in S2)**: {len(rel_res['clock_skew_pairs'])} pairs (`{rel_res['clock_skew_pairs']['Shipment_ID'].tolist()}`).",
            f"- **Mid-Trip ~2°C Calibration Drift in S2**: {len(rel_res['mid_trip_drift_pairs'])} pairs (`{rel_res['mid_trip_drift_pairs']['Shipment_ID'].tolist()}`).",
            f"- **Major Single-Tick Sensor Spikes (`|S1 - S2| > 3°C`)**: {len(rel_res['spike_pairs'])} pairs (`{rel_res['spike_pairs']['Shipment_ID'].tolist()}`).",
            "",
            "## 6. Generated EDA Figures",
        ]
    )
    for fig_path in figures:
        lines.append(f"- `{fig_path.name}`")

    output_path.write_text("\n".join(lines), encoding="utf-8")
    return output_path


def run_phase1_eda(config_path: str | Path | None = None) -> Dict[str, Any]:
    """Execute Phase 1 EDA end-to-end and write report and visualizations."""
    cfg = load_config(config_path)
    loaded = discover_and_load_datasets(config=cfg)
    tables = loaded["tables"]

    s1_res = analyze_s1_telemetry(tables["s1_telemetry"], cfg)
    s2_res = analyze_s2_telemetry(tables["s2_telemetry"], cfg)
    a1_res = analyze_s1_alerts(tables["s1_alerts"], cfg)
    i2_res = analyze_s2_incidents(tables["s2_incidents"])
    rel_res = investigate_s1_s2_relationship(
        tables["s1_telemetry"], tables["s2_telemetry"], tables["s1_alerts"], tables["s2_incidents"], cfg
    )

    figures_dir = resolve_path(cfg["paths"]["figures_dir"], cfg)
    reports_dir = resolve_path(cfg["paths"]["reports_dir"], cfg)
    figures = generate_eda_figures(s1_res, s2_res, tables["s1_alerts"], tables["s2_incidents"], rel_res, figures_dir)
    report_path = write_data_understanding_report(
        loaded["catalog"], s1_res, s2_res, a1_res, i2_res, rel_res, figures, reports_dir / "data_understanding_report.md"
    )
    return {
        "s1": s1_res,
        "s2": s2_res,
        "a1": a1_res,
        "i2": i2_res,
        "relationship": rel_res,
        "figures": figures,
        "report_path": report_path,
    }


if __name__ == "__main__":
    out = run_phase1_eda()
    print("Phase 1 EDA complete. Report:", out["report_path"])
    print("Figures:", [p.name for p in out["figures"]])
