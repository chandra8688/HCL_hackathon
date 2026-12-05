# Phase 1 — Data Understanding & Exploratory Data Analysis Report

## 1. Dataset Discovery Inventory

| Source File | Sheet Name | Assigned Role | Excluded | Rows | Columns |
|---|---|---|---|---:|---:|
| Cold_Chain_All_13_Scenarios_Dataset.xlsx | S1 Logistics Telemetry | s1_telemetry | False | 2002 | 16 |
| Cold_Chain_All_13_Scenarios_Dataset.xlsx | S1 Alert Activity | s1_alerts | False | 257 | 15 |
| Cold_Chain_All_13_Scenarios_Dataset.xlsx | S2 Carrier Telemetry | s2_telemetry | False | 2011 | 14 |
| Cold_Chain_All_13_Scenarios_Dataset.xlsx | S2 Carrier Incidents | s2_incidents | False | 19 | 11 |
| Cold_Chain_All_13_Scenarios_Dataset.xlsx | ORGANIZER - REMOVE TO SHARE | N/A | True | 13 | 3 |

## 2. Dataset Profile: S1 Logistics Telemetry
- **Rows / Columns**: 2002 rows × 16 columns
- **Exact Duplicate Rows**: 4
- **Key Duplicate Rows**: 8

| column | dtype | missing_count | missing_pct | n_unique |
| --- | --- | --- | --- | --- |
| Shipment_ID | object | 0 | 0.0 | 48 |
| Product | object | 0 | 0.0 | 4 |
| Min_C | int64 | 0 | 0.0 | 4 |
| Max_C | int64 | 0 | 0.0 | 4 |
| Vehicle_ID | object | 0 | 0.0 | 16 |
| Timestamp_IST | object | 0 | 0.0 | 504 |
| Sensor_ID | object | 0 | 0.0 | 48 |
| Temp_C | float64 | 0 | 0.0 | 677 |
| Humidity_Pct | float64 | 0 | 0.0 | 121 |
| Ambient_C | float64 | 0 | 0.0 | 101 |
| Door_Open | int64 | 0 | 0.0 | 2 |
| Refrigeration_Status | object | 0 | 0.0 | 2 |
| Compressor_Util_Pct | float64 | 0 | 0.0 | 172 |
| Speed_Kmph | float64 | 0 | 0.0 | 627 |
| Shipment_Status | object | 0 | 0.0 | 2 |
| Recorded_At_IST | object | 0 | 0.0 | 1266 |

## 2. Dataset Profile: S2 Carrier Telemetry
- **Rows / Columns**: 2011 rows × 14 columns
- **Exact Duplicate Rows**: 3
- **Key Duplicate Rows**: 6

| column | dtype | missing_count | missing_pct | n_unique |
| --- | --- | --- | --- | --- |
| Carrier_Ref | object | 0 | 0.0 | 48 |
| Vehicle_Ref | object | 0 | 0.0 | 16 |
| Observed_UTC | object | 0 | 0.0 | 504 |
| Probe_ID | object | 0 | 0.0 | 48 |
| Temp_C | float64 | 39 | 1.94 | 761 |
| Humidity_Pct | float64 | 0 | 0.0 | 141 |
| Ambient_C | float64 | 0 | 0.0 | 101 |
| Door_Event | object | 0 | 0.0 | 2 |
| Cooling_Status | object | 0 | 0.0 | 2 |
| Compressor_Util_Pct | float64 | 0 | 0.0 | 348 |
| Speed_Kmph | float64 | 0 | 0.0 | 620 |
| Carrier_Status | object | 0 | 0.0 | 2 |
| Incident_Note | object | 2006 | 99.75 | 1 |
| Recorded_UTC | object | 0 | 0.0 | 1051 |

## 2. Dataset Profile: S1 Alert Activity
- **Rows / Columns**: 257 rows × 15 columns
- **Exact Duplicate Rows**: 0
- **Key Duplicate Rows**: 0

| column | dtype | missing_count | missing_pct | n_unique |
| --- | --- | --- | --- | --- |
| Alert_ID | object | 0 | 0.0 | 87 |
| Shipment_ID | object | 0 | 0.0 | 48 |
| Equipment_ID | object | 0 | 0.0 | 16 |
| Created_IST | object | 0 | 0.0 | 87 |
| Alert_Type | object | 0 | 0.0 | 6 |
| Severity | object | 0 | 0.0 | 4 |
| Predicted_Risk_Pct | float64 | 63 | 24.51 | 156 |
| Status | object | 0 | 0.0 | 5 |
| Assigned_To | object | 87 | 33.85 | 7 |
| Action_Time_IST | object | 0 | 0.0 | 257 |
| Action_Type | object | 0 | 0.0 | 9 |
| Action_By | object | 0 | 0.0 | 8 |
| Investigation_Notes | object | 254 | 98.83 | 1 |
| Corrective_Action | object | 256 | 99.61 | 1 |
| Closed_IST | object | 240 | 93.39 | 17 |

## 2. Dataset Profile: S2 Carrier Incidents
- **Rows / Columns**: 19 rows × 11 columns
- **Exact Duplicate Rows**: 0
- **Key Duplicate Rows**: 0

| column | dtype | missing_count | missing_pct | n_unique |
| --- | --- | --- | --- | --- |
| Carrier_Ref | object | 0 | 0.0 | 17 |
| Vehicle_Ref | object | 0 | 0.0 | 11 |
| Event_Time_UTC | object | 0 | 0.0 | 19 |
| Event_Type | object | 0 | 0.0 | 3 |
| Event_Details | object | 0 | 0.0 | 3 |
| Severity | object | 0 | 0.0 | 3 |
| Equipment_ID | object | 0 | 0.0 | 11 |
| Reported_UTC | object | 0 | 0.0 | 19 |
| Carrier_Action | object | 0 | 0.0 | 3 |
| Carrier_Alert_ID | object | 0 | 0.0 | 19 |
| Carrier_Alert_Status | object | 0 | 0.0 | 3 |

## 3. Telemetry Findings (S1 & S2)
- **S1 Unique Entities**: 48 shipments, 16 vehicles, 48 sensors.
- **S2 Unique Entities**: 48 carrier refs, 16 vehicles, 48 probes.
- **S1 UTC Measurement Range**: `2026-11-20 04:30:00` to `2026-11-25 18:20:00` (IST = UTC + 05:30).
- **S2 UTC Measurement Range**: `2026-11-20 04:30:00` to `2026-11-25 18:20:00`.
- **S1 Sampling Intervals (min)**: `{10.0: 1944, 40.0: 6}` — 6 monitoring gaps (>15 min) across ['SH1008', 'SH1016', 'SH1024', 'SH1032', 'SH1040', 'SH1048'].
- **S2 Sampling Intervals (min)**: `{10.0: 1956, 30.0: 4}` — 4 monitoring gaps (>15 min) across ['CR5012', 'CR5024', 'CR5036', 'CR5048']; plus 39 `NaN` `Temp_C` readings across ['CR5015', 'CR5030', 'CR5045'].
- **Out-of-Order Arrivals (`Recorded_At[t] < Recorded_At[t-1]`)**: S1 = 376 rows across 48 shipments; S2 = 383 rows across 48 carrier refs.
- **S1 Excursions**: 280 rows (280 above `Max_C`, 0 below `Min_C`) across 18 shipments: `['SH1005', 'SH1007', 'SH1010', 'SH1011', 'SH1014', 'SH1015', 'SH1020', 'SH1021', 'SH1022', 'SH1025', 'SH1028', 'SH1030', 'SH1033', 'SH1035', 'SH1040', 'SH1042', 'SH1044', 'SH1045']`.
- **Potential Single-Tick Sensor Spikes (`|ΔT| > 3°C`)**: 4 rows across ['SH1011', 'SH1022', 'SH1033', 'SH1044'].
- **Equipment Malfunctions (`Fault` status)**: S1 = 65 rows across ['SH1009', 'SH1018', 'SH1027', 'SH1036', 'SH1045']; S2 = 70 rows across ['CR5009', 'CR5018', 'CR5027', 'CR5036', 'CR5045'].

### Product-Specific Permissible Temperature Limits
| Product | Min_C | Max_C | n_shipments | shipments |
| --- | --- | --- | --- | --- |
| Biological D | -20 | -15 | 12 | ['SH1004', 'SH1008', 'SH1012', 'SH1016', 'SH1020', 'SH1024', 'SH1028', 'SH1032', 'SH1036', 'SH1040', 'SH1044', 'SH1048'] |
| Insulin B | 2 | 6 | 1 | ['SH1018'] |
| Insulin B | 2 | 8 | 11 | ['SH1002', 'SH1006', 'SH1010', 'SH1014', 'SH1022', 'SH1026', 'SH1030', 'SH1034', 'SH1038', 'SH1042', 'SH1046'] |
| Medicine C | 3 | 25 | 1 | ['SH1027'] |
| Medicine C | 15 | 25 | 11 | ['SH1003', 'SH1007', 'SH1011', 'SH1015', 'SH1019', 'SH1023', 'SH1031', 'SH1035', 'SH1039', 'SH1043', 'SH1047'] |
| Vaccine A | 2 | 8 | 12 | ['SH1001', 'SH1005', 'SH1009', 'SH1013', 'SH1017', 'SH1021', 'SH1025', 'SH1029', 'SH1033', 'SH1037', 'SH1041', 'SH1045'] |

### S1 Numeric Summary
| index | Temp_C | Humidity_Pct | Ambient_C | Compressor_Util_Pct | Speed_Kmph | arrival_delay_min |
| --- | --- | --- | --- | --- | --- | --- |
| count | 1998.0 | 1998.0 | 1998.0 | 1998.0 | 1998.0 | 1998.0 |
| mean | 4.381 | 53.164 | 33.997 | 50.012 | 32.039 | 5.622 |
| std | 13.546 | 3.432 | 2.898 | 11.069 | 18.855 | 7.157 |
| min | -17.69 | 47.0 | 29.0 | 40.0 | 0.0 | 0.0 |
| 25% | 4.85 | 50.225 | 31.5 | 43.9 | 15.725 | 0.0 |
| 50% | 5.27 | 53.2 | 34.0 | 47.6 | 32.0 | 1.0 |
| 75% | 19.83 | 56.1 | 36.6 | 51.8 | 48.5 | 4.0 |
| max | 28.5 | 59.0 | 39.0 | 100.0 | 65.0 | 18.0 |

### S2 Numeric Summary
| index | Temp_C | Humidity_Pct | Ambient_C | Compressor_Util_Pct | Speed_Kmph | arrival_delay_min |
| --- | --- | --- | --- | --- | --- | --- |
| count | 1969.0 | 2008.0 | 2008.0 | 2008.0 | 2008.0 | 2008.0 |
| mean | 3.8 | 52.889 | 34.039 | 49.969 | 33.161 | 6.827 |
| std | 13.729 | 3.926 | 2.887 | 11.286 | 19.066 | 7.86 |
| min | -19.86 | 46.0 | 29.0 | 35.5 | 0.0 | 0.0 |
| 25% | -12.64 | 49.5 | 31.6 | 43.8 | 16.275 | 2.0 |
| 50% | 5.26 | 53.0 | 34.1 | 47.8 | 33.55 | 5.0 |
| 75% | 11.55 | 56.2 | 36.5 | 52.1 | 49.6 | 20.0 |
| max | 26.79 | 60.0 | 39.0 | 100.0 | 65.0 | 20.0 |

## 4. Historical Incidents & Alerts (S1 Alerts & S2 Carrier Incidents)
- **S1 Alert Activity**: 87 unique `Alert_ID`s across 48 shipments and 16 equipment units.
  - Alert Types (unique alerts): `{'Excursion Prediction': 22, 'Sensor Anomaly': 20, 'Equipment Risk': 20, 'Monitoring Gap': 20, 'Cooling Instability': 3, 'Actual Excursion': 2}`
  - Severities (unique alerts): `{'High': 24, 'Critical': 23, 'Medium': 21, 'Low': 19}`
  - Final Statuses: `{'Open': 20, 'Investigating': 18, 'Closed': 17, 'Resolved': 16, 'Acknowledged': 16}`
  - Action Types: `{'Generated': 87, 'Acknowledged': 67, 'Investigation started': 48, 'Resolved': 33, 'Closed': 17, 'Escalated': 2, 'Assigned': 1, 'Corrective action recorded': 1, 'Reopened investigation': 1}`
- **S2 Carrier Incidents**: 19 unique incidents across 17 carrier refs and 11 equipment units.
  - Event Types: `{'Temperature excursion': 9, 'Cooling instability': 5, 'Delivery confirmation': 5}`
  - Severities: `{'Critical': 9, 'High': 5, 'Low': 5}`
  - Statuses: `{'Investigating': 9, 'Open': 5, 'Closed': 5}`

## 5. S1 & S2 Relationship Investigation
- **Verified 1-to-1 Shipment Mapping (`SH10xx <-> CR50xx`)**: `True` (all 48 pairs verified on `Vehicle_ID`, temporal overlap, and physical temperature/door alignment).
- **Independent Sensor Evidence**: median across-shipment median `|S1 - S2|` = 0.105°C, mean temperature correlation = 0.647, mean ambient correlation = -0.024. S1 (`OPS-xxx`) and S2 (`CAR-xxx`) are independent sensors measuring the same compartment.
- **Clock Skew Detected (+10 min in S2)**: 3 pairs (`['SH1013', 'SH1026', 'SH1039']`).
- **Mid-Trip ~2°C Calibration Drift in S2**: 8 pairs (`['SH1006', 'SH1012', 'SH1018', 'SH1024', 'SH1030', 'SH1036', 'SH1042', 'SH1048']`).
- **Major Single-Tick Sensor Spikes (`|S1 - S2| > 3°C`)**: 4 pairs (`['SH1011', 'SH1022', 'SH1033', 'SH1044']`).

## 6. Generated EDA Figures
- `01_product_temperature_distributions.png`
- `02_s1_s2_sensor_disagreement.png`
- `03_scenario_telemetry_profiles.png`
- `04_arrival_delays_and_out_of_order.png`
- `05_alerts_and_carrier_incidents.png`
- `06_compressor_and_ambient_distributions.png`