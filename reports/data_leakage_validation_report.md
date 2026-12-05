# Phase 3 — Data Leakage Validation & Partition Report

## 1. Automated Leakage Checks
| check | passed |
| --- | --- |
| no_shipment_split_across_partitions | True |
| chronological_train_before_val_before_test | True |
| s1_and_s2_same_partition | True |
| no_forbidden_columns_in_model1 | True |
| no_forbidden_columns_in_model2 | True |
| late_s2_masked_at_prediction_time | True |
| positive_targets_in_all_partitions | True |
| prediction_time_not_before_measurement_time | True |
| all_passed | True |

- **Late S2 Readings Masked at Prediction Time**: 1139 rows where `s2_rec_utc > prediction_time_utc` had `s2_temp_c_at_t_avail` masked to `NaN`.

## 2. Splitting Strategy Justification
- **Strategy**: Chronological shipment-based 70:15:15 partition (`34 / 7 / 7` shipments sorted by shipment start timestamp).
- **Why shipment-based chronological split**: Telemetry observations within a shipment share overlapping 30-min rolling/lag windows and 30-min future target windows. Splitting by row would leak future targets across partitions. Grouping by shipment while preserving chronological order keeps S1 & S2 paired together, guarantees zero target-window boundary crossings, ensures future days appear only in `val` and `test`, and preserves positive excursion cases across all 3 partitions.

## 3. Model 1 Partition & Target Distribution
| split | n_rows | n_shipments | valid_labels | pos_labels | neg_labels | uncertain_labels | t0_min | t1_max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| train | 1428 | 34 | 1330 | 219 | 1111 | 98 | 2026-11-20 04:30:00 | 2026-11-24 12:20:00 |
| val | 294 | 7 | 275 | 38 | 237 | 19 | 2026-11-24 06:30:00 | 2026-11-25 11:20:00 |
| test | 294 | 7 | 271 | 49 | 222 | 23 | 2026-11-25 05:30:00 | 2026-11-25 18:20:00 |

## 4. Model 2 Anomaly Evaluation Reference Distribution
| split | suspected_anomaly | verified_anomaly | verified_normal |
| --- | --- | --- | --- |
| train | 246 | 130 | 1052 |
| val | 36 | 32 | 226 |
| test | 57 | 22 | 215 |