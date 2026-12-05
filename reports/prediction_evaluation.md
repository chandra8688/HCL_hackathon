# Phase 6 — Predictive Model Evaluation & Explainability Report

## 1. Validation Model Comparison (Threshold = 0.50)
| candidate_id | model_family | weighting | accuracy | precision | recall | f1 | roc_auc | pr_auc | brier | fpr | fnr | tn | fp | fn | tp | preventive_pr_auc | preventive_recall_at_50 | episodes_predicted_within_30m | episodes_total | false_warning_episodes | mean_lead_time_min |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| logreg_default | LogisticRegression | default | 0.9927 | 1.0 | 0.9474 | 0.973 | 0.9998 | 0.9987 | 0.0065 | 0.0 | 0.0526 | 237 | 0 | 2 | 36 | 0.9798 | 0.7778 | 2 | 2 | 0 | 22.5 |
| catboost_default_0 | CatBoost | default | 0.9855 | 1.0 | 0.8947 | 0.9444 | 0.9998 | 0.9986 | 0.0114 | 0.0 | 0.1053 | 237 | 0 | 4 | 34 | 0.9765 | 0.5556 | 2 | 2 | 0 | 19.5 |
| lightgbm_balanced_4 | LightGBM | balanced | 0.9855 | 0.9722 | 0.9211 | 0.9459 | 0.9996 | 0.9973 | 0.0113 | 0.0042 | 0.0789 | 236 | 1 | 3 | 35 | 0.9536 | 0.6667 | 2 | 2 | 0 | 22.5 |
| xgboost_default_0 | XGBoost | default | 0.9891 | 1.0 | 0.9211 | 0.9589 | 0.9996 | 0.9973 | 0.0114 | 0.0 | 0.0789 | 237 | 0 | 3 | 35 | 0.9536 | 0.6667 | 2 | 2 | 0 | 22.5 |
| trend_baseline | TemperatureTrendBaseline | none | 0.9745 | 0.9697 | 0.8421 | 0.9014 | 0.9988 | 0.9923 | 0.0152 | 0.0042 | 0.1579 | 236 | 1 | 6 | 32 | 0.8409 | 0.3333 | 1 | 2 | 0 | 16.0 |

## 2. Selected Model & Calibration Check
- **Selected Model**: `logreg_default` (`LogisticRegression`)
- **Raw Validation Brier Score**: `0.0065` vs **Grouped Sigmoid Calibrated Brier Score**: `0.0111` (`use_calibrator = False`)
- **Selected Operational Alert Threshold**: `40%` (`0.4`)

## 3. Validation Threshold Sweep
| threshold_pct | precision | recall | f1 | missed_excursions | false_alarms | episodes_predicted_within_30m | mean_lead_time_min |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 30 | 0.9487 | 0.9737 | 0.961 | 1 | 2 | 2 | 25.5 |
| 40 | 1.0 | 0.9737 | 0.9867 | 1 | 0 | 2 | 25.5 |
| 50 | 1.0 | 0.9474 | 0.973 | 2 | 0 | 2 | 22.5 |
| 60 | 1.0 | 0.9211 | 0.9589 | 3 | 0 | 2 | 19.0 |
| 70 | 1.0 | 0.8947 | 0.9444 | 4 | 0 | 2 | 16.0 |
| 80 | 1.0 | 0.8421 | 0.9143 | 6 | 0 | 1 | 16.0 |
| 90 | 1.0 | 0.7895 | 0.8824 | 8 | 0 | 0 | nan |

## 4. Final Held-Out Test Evaluation (Frozen Model)
- **Observation-level Test Metrics**: `{'accuracy': 0.9926, 'precision': 0.9796, 'recall': 0.9796, 'f1': 0.9796, 'roc_auc': 0.9962, 'pr_auc': 0.9676, 'brier': 0.013, 'fpr': 0.0045, 'fnr': 0.0204, 'tn': 221, 'fp': 1, 'fn': 1, 'tp': 48}`
- **Preventive-only Test Metrics (`is_currently_in_excursion == 0`)**: `{'accuracy': 0.9956, 'precision': 1.0, 'recall': 0.875, 'f1': 0.9333, 'roc_auc': 0.9994, 'pr_auc': 0.9861, 'brier': 0.0102, 'fpr': 0.0, 'fnr': 0.125, 'tn': 221, 'fp': 0, 'fn': 1, 'tp': 7}`
- **Incident-level Test Metrics**: `{'actual_excursion_episodes': 2, 'predicted_episodes_within_30m': 2, 'extended_early_warning_episodes': 0, 'missed_episodes': 0, 'false_warning_episodes': 1, 'mean_lead_time_min': 28.0, 'min_lead_time_min': 26.0, 'max_lead_time_min': 30.0}`

### Held-Out Test Episode Details
| shipment_id | episode_type | actual_excursion_ts | first_warning_pred_time | lead_time_min | outcome |
| --- | --- | --- | --- | --- | --- |
| SH1042 | excursion | 2026-11-25 08:40:00 | 2026-11-25 08:10:00 | 30.0 | predicted_within_30m_horizon |
| SH1044 | normal | NaT | 2026-11-25 10:41:00 | nan | false_warning_episode |
| SH1045 | excursion | 2026-11-25 11:40:00 | 2026-11-25 11:14:00 | 26.0 | predicted_within_30m_horizon |

## 5. Top 15 Global SHAP Features (Validation)
| feature | mean_abs_shap |
| --- | --- |
| temp_pct_of_range | 1.746931107413008 |
| dist_to_upper_limit_c | 1.2746558149301035 |
| min_margin_to_limit_c | 1.2662318989067658 |
| is_currently_in_excursion | 1.0321968674051545 |
| door_open_count_60m | 0.7626054822950189 |
| dist_to_lower_limit_c | 0.5631397798867361 |
| compressor_util_pct | 0.3557635595350141 |
| allowed_range_c | 0.3149786778588635 |
| s1_s2_latest_abs_diff_c | 0.28006082782470043 |
| max_c | 0.2713523959923594 |
| humidity_pct | 0.25077137927208004 |
| causal_window_reading_count_30m | 0.22494707724571958 |
| temp_lag_10m | 0.21686766182225375 |
| speed_kmph | 0.21018070015568066 |
| min_c | 0.20094917505111187 |

### High-Risk Preventive Explanation Sample
- **Observation**: `SH1035` @ `2026-11-24 11:30:00`, prob=`0.9102`
  - Position within permitted temperature range = 0.966 (increases excursion log-odds by +2.171)
  - Distance to upper temperature limit (°C) = 0.340 (increases excursion log-odds by +1.723)
  - Minimum margin to product limit (°C) = 0.340 (increases excursion log-odds by +1.717)
  - Distance to lower temperature limit (°C) = 9.660 (increases excursion log-odds by +1.401)
  - Currently outside permitted limits = 0.000 (decreases excursion log-odds by -0.814)
  - door_open_count_60m = 0.000 (increases excursion log-odds by +0.481)
  - allowed_range_c = 10.000 (decreases excursion log-odds by -0.455)
  - max_c = 25.000 (decreases excursion log-odds by -0.381)

### Low-Risk Sample Explanation
- **Observation**: `SH1039` @ `2026-11-24 12:40:00`, prob=`0.0000`
  - door_open_count_60m = 2.000 (decreases excursion log-odds by -4.582)
  - Minimum margin to product limit (°C) = 4.720 (decreases excursion log-odds by -2.605)
  - Distance to upper temperature limit (°C) = 4.720 (decreases excursion log-odds by -2.568)
  - Position within permitted temperature range = 0.528 (decreases excursion log-odds by -1.512)
  - Currently outside permitted limits = 0.000 (decreases excursion log-odds by -0.814)
  - Compartment humidity (%) = 47.700 (decreases excursion log-odds by -0.498)
  - allowed_range_c = 10.000 (decreases excursion log-odds by -0.455)
  - max_c = 25.000 (decreases excursion log-odds by -0.381)