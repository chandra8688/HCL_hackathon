# Phase 2 — Data Integration Report (S1 & S2 Alignment)

## 1. Integration Summary
- **Unified Grid Rows**: 2016 (48 shipments × 42 expected 10-minute slots).
- **Verified 1-to-1 Mapping**: 48/48 `Shipment_ID <-> Carrier_Ref` pairs validated via `Vehicle_ID`, time-window overlap, door-event match, and temperature consistency.
- **Clock Skew Calibration**: S2 timestamps on `['SH1013', 'SH1026', 'SH1039']` (`CR5013, CR5026, CR5039`) exhibited a verified **+10 min** clock skew; calibrating this offset eliminates 4 spurious door mismatches and raises S1-aligned coverage from 99.45% (1987/1998) to **99.6%** (1990/1998) and S2 coverage to **99.1%** (1990/2008).

## 2. Unmatched & Conflicting Records
- **S1 Missing Slot Rows (covered by S2)**: 18
- **S2 Missing Slot Rows (covered by S1)**: 8
- **S2 `Temp_C` Missing While Row Present**: 39
- **Both Sources Missing Temperature**: 0
- **Major Sensor Conflicts (`|S1 - S2| > 3°C`)**: 4
- **Moderate Sensor Disagreement (`|S1 - S2| > 1.5°C`)**: 191
- **Shipment vs Carrier Status Conflicts**: 12 (carrier marked `Delivered` while S1 still `In Transit`)
- **Cooling Status Conflicts**: 5
- **Door Status Conflicts (post-calibration)**: 0

## 3. Sample Verified Shipment Mapping (First 15 Pairs)
| shipment_id | carrier_ref | vehicle_id | sensor_id | probe_id | s2_clock_offset_min | matched_rows | median_abs_temp_diff_c | door_mismatches | mapping_confidence |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| SH1001 | CR5001 | VH100 | OPS-001 | CAR-001 | 0 | 42 | 0.06 | 0 | verified_1to1 |
| SH1002 | CR5002 | VH100 | OPS-002 | CAR-002 | 0 | 42 | 0.09 | 0 | verified_1to1 |
| SH1003 | CR5003 | VH100 | OPS-003 | CAR-003 | 0 | 42 | 0.09 | 0 | verified_1to1 |
| SH1004 | CR5004 | VH101 | OPS-004 | CAR-004 | 0 | 42 | 0.1 | 0 | verified_1to1 |
| SH1005 | CR5005 | VH101 | OPS-005 | CAR-005 | 0 | 42 | 0.11 | 0 | verified_1to1 |
| SH1006 | CR5006 | VH101 | OPS-006 | CAR-006 | 0 | 42 | 2.0 | 0 | verified_1to1 |
| SH1007 | CR5007 | VH102 | OPS-007 | CAR-007 | 0 | 42 | 0.09 | 0 | verified_1to1 |
| SH1008 | CR5008 | VH102 | OPS-008 | CAR-008 | 0 | 39 | 0.11 | 0 | verified_1to1 |
| SH1009 | CR5009 | VH102 | OPS-009 | CAR-009 | 0 | 42 | 0.1 | 0 | verified_1to1 |
| SH1010 | CR5010 | VH103 | OPS-010 | CAR-010 | 0 | 42 | 0.135 | 0 | verified_1to1 |
| SH1011 | CR5011 | VH103 | OPS-011 | CAR-011 | 0 | 42 | 0.125 | 0 | verified_1to1 |
| SH1012 | CR5012 | VH103 | OPS-012 | CAR-012 | 0 | 40 | 1.97 | 0 | verified_1to1 |
| SH1013 | CR5013 | VH104 | OPS-013 | CAR-013 | 10 | 42 | 0.125 | 0 | verified_1to1 |
| SH1014 | CR5014 | VH104 | OPS-014 | CAR-014 | 0 | 42 | 0.09 | 0 | verified_1to1 |
| SH1015 | CR5015 | VH104 | OPS-015 | CAR-015 | 0 | 42 | 0.1 | 0 | verified_1to1 |