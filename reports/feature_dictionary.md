# Phase 3 — Feature Dictionary

- **Model 1 (Excursion Prediction) Features**: 48
- **Model 2 (Isolation Forest Anomaly Detection) Features**: 23
- All rolling, lag, trend, and cross-sensor features strictly enforce causal arrival (`ts_utc <= t` AND `rec_utc <= prediction_time_utc`).

| feature | associated_model | calculation | purpose |
| --- | --- | --- | --- |
| internal_temp_c | Model 1 & Model 2 | Current S1 temperature (or available S2 at gap) | Primary compartment thermal state |
| s1_temp_c | Model 1 (Prediction) | Current S1 logistics temperature available at prediction time | Preserve S1 source separately |
| s2_temp_c_at_t_avail | Model 1 (Prediction) | Current S2 carrier temp if s2_rec_utc <= prediction_time_utc else NaN | Causally available S2 reading |
| s2_temp_c_latest_avail | Model 1 (Prediction) | Most recent already-arrived S2 temp (s2_rec_utc <= prediction_time_utc) | Latest carrier corroboration |
| ambient_c | Model 1 & Model 2 | External ambient temperature (°C) | Thermal heat-gain load |
| humidity_pct | Model 1 & Model 2 | Compartment relative humidity (%) | Environmental context & sensor health |
| compressor_util_pct | Model 1 & Model 2 | Refrigeration compressor utilization (%) | Cooling effort / equipment stress |
| door_open | Model 1 & Model 2 | Current door state (1=Open, 0=Closed) | Warm air ingress trigger |
| door_open_freq_30m | Model 1 & Model 2 | Causal mean door-open fraction over [t-30m, t] | Recent door opening frequency |
| door_open_count_60m | Model 1 (Prediction) | Causal count of door-open ticks over [t-60m, t] | Cumulative recent door exposure |
| speed_kmph | Model 1 (Prediction) | Vehicle speed (km/h) | Transit vs stopped/unloading context |
| refrigeration_fault_flag | Model 1 & Model 2 | 1 if available S1 or S2 reports Fault status else 0 | Direct equipment fault signal |
| min_c | Model 1 (Prediction) | Product/shipment-specific minimum permissible temperature (°C) | Lower compliance bound |
| max_c | Model 1 (Prediction) | Product/shipment-specific maximum permissible temperature (°C) | Upper compliance bound |
| allowed_range_c | Model 1 (Prediction) | max_c - min_c (°C) | Product thermal tolerance width |
| dist_to_upper_limit_c | Model 1 (Prediction) | max_c - internal_temp_c (°C) | Headroom before upper excursion |
| dist_to_lower_limit_c | Model 1 (Prediction) | internal_temp_c - min_c (°C) | Headroom before lower excursion |
| min_margin_to_limit_c | Model 1 (Prediction) | min(dist_to_upper_limit_c, dist_to_lower_limit_c) | Tightest margin to either bound |
| temp_pct_of_range | Model 1 (Prediction) | (internal_temp_c - min_c) / allowed_range_c | Normalized position inside limits |
| is_currently_in_excursion | Model 1 (Prediction) | 1 if internal_temp_c outside [min_c, max_c] else 0 | Current breach state |
| ambient_minus_internal_c | Model 1 & Model 2 | ambient_c - internal_temp_c (°C) | Thermal gradient driving heat transfer |
| temp_lag_10m | Model 1 (Prediction) | Causal temperature at t-10m if arrived by prediction_time_utc | Short lag state |
| temp_lag_20m | Model 1 (Prediction) | Causal temperature at t-20m if arrived by prediction_time_utc | Medium lag state |
| temp_lag_30m | Model 1 (Prediction) | Causal temperature at t-30m if arrived by prediction_time_utc | 30-minute lag state |
| temp_change_10m | Model 1 (Prediction) | internal_temp_c - latest prior arrived temp | Instantaneous temperature delta |
| temp_rate_c_per_min | Model 1 & Model 2 | temp_change_10m / elapsed_minutes_since_prior | Instantaneous rate of change (°C/min) |
| temp_trend_10m_c_per_min | Model 1 (Prediction) | Causal OLS slope over available readings in [t-10m, t] | 10-min thermal trajectory |
| temp_trend_20m_c_per_min | Model 1 (Prediction) | Causal OLS slope over available readings in [t-20m, t] | 20-min thermal trajectory |
| temp_trend_30m_c_per_min | Model 1 (Prediction) | Causal OLS slope over available readings in [t-30m, t] | 30-min thermal trajectory |
| compressor_util_change_10m | Model 1 & Model 2 | compressor_util_pct(t) - compressor_util_pct(t-10m) | Short-term compressor ramp |
| compressor_util_change_30m | Model 1 & Model 2 | compressor_util_pct(t) - compressor_util_pct(t-30m) | 30-min compressor ramp |
| rolling_temp_mean_30m | Model 1 (Prediction) | Causal mean temperature over [t-30m, t] | 30-min baseline temperature |
| rolling_temp_std_30m | Model 1 & Model 2 | Causal std dev of temperature over [t-30m, t] | 30-min thermal volatility |
| rolling_temp_min_30m | Model 1 (Prediction) | Causal min temperature over [t-30m, t] | 30-min lower envelope |
| rolling_temp_max_30m | Model 1 (Prediction) | Causal max temperature over [t-30m, t] | 30-min upper envelope |
| rolling_temp_mean_60m | Model 1 (Prediction) | Causal mean temperature over [t-60m, t] | 60-min baseline temperature |
| rolling_temp_std_60m | Model 1 & Model 2 | Causal std dev of temperature over [t-60m, t] | 60-min thermal volatility |
| s1_s2_temp_diff_avail_c | Model 1 (Prediction) | s1_temp_c - s2_temp_c_at_t_avail | Signed contemporaneous sensor disagreement |
| s1_s2_abs_diff_avail_c | Model 1 & Model 2 | \|s1_temp_c - s2_temp_c_at_t_avail\| | Magnitude of contemporaneous disagreement |
| s1_s2_latest_abs_diff_c | Model 1 & Model 2 | \|s1_temp_c - s2_temp_c_latest_avail\| | Disagreement vs latest arrived S2 reading |
| s1_missing_flag | Model 1 (Prediction) | 1 if S1 reading unavailable at prediction time else 0 | S1 missing-data indicator |
| s2_missing_or_unarrived_flag | Model 1 (Prediction) | 1 if S2 unavailable/not yet arrived at prediction time else 0 | S2 availability indicator |
| s2_temp_missing_flag | Model 1 (Prediction) | 1 if S2 Temp_C is NaN in source telemetry else 0 | S2 probe dropout indicator |
| time_since_last_s1_reading_min | Model 1 & Model 2 | Minutes since latest arrived prior S1 reading | S1 monitoring gap / staleness |
| time_since_last_s2_reading_min | Model 1 & Model 2 | Minutes since latest arrived prior S2 reading | S2 monitoring gap / staleness |
| s1_arrival_delay_min | Model 1 (Prediction) | s1_rec_utc - ts_utc (minutes) | S1 network/ingestion delay |
| s2_arrival_delay_avail_min | Model 1 (Prediction) | s2_rec_utc - ts_utc if arrived by prediction_time_utc else NaN | S2 ingestion delay |
| causal_window_reading_count_30m | Model 1 (Prediction) | Number of causally arrived readings in [t-30m, t] | Data density / reliability signal |
| temp_jump_10m_abs | Model 2 (Anomaly) | \|temp_change_10m\| | Magnitude of sudden temperature jump |
| temp_detrended_fluctuation_30m | Model 2 (Anomaly) | internal_temp_c - rolling_temp_mean_30m | Deviation from recent mean |
| temp_trend_residual_30m | Model 2 (Anomaly) | internal_temp_c minus OLS extrapolation from [t-30m, t) | Spike / sudden deviation beyond trend |
| temp_change_per_comp_change | Model 2 (Anomaly) | temp_change_10m / (\|compressor_util_change_10m\| + 1) | Thermal response relative to compressor shift |
| cooling_stress_index | Model 2 (Anomaly) | (compressor_util_pct / 100) * max(temp_trend_30m, 0) * 100 | Temperature rise despite high compressor load |
| is_monitoring_gap_rule | Model 2 (Anomaly) | 1 if S1 missing at t or time_since_last_s1 > 15 min else 0 | Timestamp-based monitoring gap rule |