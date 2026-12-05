# Phase 2 — Data Quality Report (Telemetry Pipelines)

## 1. Deduplication & Cleaning Summary
| source | raw_rows | exact_duplicates_removed | remaining_key_duplicates | cleaned_rows | missing_temp_rows | implausible_rows | potential_spike_rows | monitoring_gap_intervals | out_of_order_arrivals |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S1 Logistics Telemetry | 2002 | 4 | 0 | 1998 | 0 | 0 | 4.0 | 6 | 376 |
| S2 Carrier Telemetry | 2011 | 3 | 0 | 2008 | 39 | 0 | nan | 4 | 383 |

## 2. Quality Policy & Preserved Anomalies
- **Confirmed Duplicates Removed**: Only exact full-row duplicates (4 in S1, 3 in S2) were removed. Zero remaining `(shipment_id, ts_utc)` or `(carrier_ref, ts_utc)` key duplicates.
- **Missing Data Handling**: Missing `Temp_C` readings (39 in S2) and missing timeline slots (18 in S1, 8 in S2) are **never filled with 0**; explicit missingness flags are retained.
- **Spikes & Conflicts Preserved**: All 4 isolated `28.5°C` spikes (`SH1011, SH1022, SH1033, SH1044`) and mid-trip `-2°C` calibration drifts (`SH1006, SH1012, SH1018, SH1024, SH1030, SH1036, SH1042, SH1048`) are preserved and flagged.
- **Timezone Standardization**: All timestamps converted to `UTC` internally with `IST (UTC+05:30)` preserved for display. Measurement timestamps (`ts_utc`) are separated from arrival timestamps (`rec_utc`).
- **Out-of-Order Arrivals**: S1 has 376 and S2 has 383 readings arriving earlier than preceding measurements (`rec_utc[t] < rec_utc[t-1]`).