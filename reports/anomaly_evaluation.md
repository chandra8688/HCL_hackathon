# Phase 6 — Anomaly Detection Evaluation Report

## 1. Validation Method Comparison (Reliable Reference Labels Only)
- Note: `suspected_anomaly` and `unlabeled` rows are excluded from negative/positive counts so uncertain rows are never treated as confirmed normals.
| method | params | precision | recall | f1 | fpr |
| --- | --- | --- | --- | --- | --- |
| IsolationForest_normFalse_c0.12 | normal_only=False, cont=0.12 | 0.6538 | 0.5312 | 0.5862 | 0.0398 |
| IsolationForest_normFalse_c0.08 | normal_only=False, cont=0.08 | 0.75 | 0.4688 | 0.5769 | 0.0221 |
| IsolationForest_normTrue_c0.12 | normal_only=True, cont=0.12 | 0.5 | 0.5938 | 0.5429 | 0.0841 |
| IsolationForest_normFalse_c0.05 | normal_only=False, cont=0.05 | 0.8125 | 0.4062 | 0.5417 | 0.0133 |
| IsolationForest_normFalse_c0.1 | normal_only=False, cont=0.1 | 0.625 | 0.4688 | 0.5357 | 0.0398 |
| IsolationForest_normTrue_c0.1 | normal_only=True, cont=0.1 | 0.4706 | 0.5 | 0.4848 | 0.0796 |
| IsolationForest_normTrue_c0.08 | normal_only=True, cont=0.08 | 0.5 | 0.4062 | 0.4483 | 0.0575 |
| PredictionResidualRF | thresh=0.3141C | 0.5217 | 0.375 | 0.4364 | 0.0487 |
| IsolationForest_normTrue_c0.05 | normal_only=True, cont=0.05 | 0.4375 | 0.2188 | 0.2917 | 0.0398 |
| StatisticalBaseline_Z3 | z>=3.0 | 0.0 | 0.0 | 0.0 | 0.0 |

## 2. Selected Anomaly Model: `IsolationForest_normFalse_c0.12`
- **Validation (ML-only vs Combined ML + Physical Rules)**: `{'ml_only': {'precision': 0.6538, 'recall': 0.5312, 'f1': 0.5862, 'fpr': 0.0398, 'indep_corroborated_recall': 0.6296, 'episodes_detected': 3, 'episodes_missed': 0, 'episodes_total': 3, 'mean_detection_delay_min': 130.0}, 'combined_ml_plus_rules': {'precision': 0.6667, 'recall': 0.6875, 'f1': 0.6769, 'fpr': 0.0487, 'indep_corroborated_recall': 0.6296, 'episodes_detected': 3, 'episodes_missed': 0, 'episodes_total': 3, 'mean_detection_delay_min': 0.0}}`
- **Held-Out Test (ML-only vs Combined ML + Physical Rules)**: `{'ml_only': {'precision': 0.5172, 'recall': 0.6818, 'f1': 0.5882, 'fpr': 0.0651, 'indep_corroborated_recall': 0.8125, 'episodes_detected': 3, 'episodes_missed': 0, 'episodes_total': 3, 'mean_detection_delay_min': 13.33}, 'combined_ml_plus_rules': {'precision': 0.5946, 'recall': 1.0, 'f1': 0.7458, 'fpr': 0.0698, 'indep_corroborated_recall': 1.0, 'episodes_detected': 3, 'episodes_missed': 0, 'episodes_total': 3, 'mean_detection_delay_min': 0.0}}`

## 3. Controlled Synthetic Anomaly Scenarios (Evaluated Separately from Real Data)
| scenario | anomaly_flag | ml_anomaly_flag | anomaly_score | detected_anomaly_types | data_reliability_status |
| --- | --- | --- | --- | --- | --- |
| 1_Sudden_Sensor_Spike | True | True | 0.3031 | sensor_anomaly | reliable |
| 2_Persistent_Sensor_Offset | True | False | -0.0364 | sensor_anomaly | reliable |
| 3_Rising_Temp_High_Compressor | True | True | 0.1244 | equipment_risk | reliable |
| 4_Cooling_Oscillations | True | True | 0.0412 | cooling_instability | reliable |
| 5_Missing_Sensor_Readings | True | False | -0.0521 | monitoring_gap | unavailable |
| 6_Normal_Refrigeration | False | False | -0.1267 | none | reliable |

## 4. Honest Limitations
- Real-data `verified_anomaly` labels combine independently corroborated events (`Fault` status, `S2 Carrier Incidents`, `S1 Alert Activity`) with rule-derived labels (monitoring gaps, `|S1-S2|>3°C` spikes); `indep_corroborated_recall` is reported separately above.
- Monitoring gaps are intentionally handled via deterministic timestamp rules rather than Isolation Forest alone.