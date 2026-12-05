-- Cold Chain Monitoring & Predictive Alert Management System
-- PostgreSQL Schema (for deployment with PostgreSQL 14+)

CREATE TABLE IF NOT EXISTS products (
    product_id VARCHAR(64) PRIMARY KEY,
    product_name VARCHAR(128) NOT NULL UNIQUE,
    default_min_c DOUBLE PRECISION NOT NULL,
    default_max_c DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS equipment (
    equipment_id VARCHAR(32) PRIMARY KEY,
    vehicle_id VARCHAR(32) NOT NULL UNIQUE,
    equipment_info TEXT
);

CREATE TABLE IF NOT EXISTS shipments (
    shipment_id VARCHAR(32) PRIMARY KEY,
    carrier_ref VARCHAR(32) NOT NULL UNIQUE,
    product_id VARCHAR(64) NOT NULL REFERENCES products(product_id),
    vehicle_id VARCHAR(32) NOT NULL,
    equipment_id VARCHAR(32) NOT NULL REFERENCES equipment(equipment_id),
    min_c DOUBLE PRECISION NOT NULL,
    max_c DOUBLE PRECISION NOT NULL,
    start_time_utc TIMESTAMP NOT NULL,
    delivery_time_utc TIMESTAMP,
    shipment_status VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS simulation_runs (
    simulation_run_id VARCHAR(64) PRIMARY KEY,
    start_time_utc TIMESTAMP NOT NULL,
    current_sim_ts_utc TIMESTAMP NOT NULL,
    playback_state VARCHAR(32) NOT NULL,
    selected_scenario VARCHAR(128),
    selected_shipment_id VARCHAR(32),
    playback_speed DOUBLE PRECISION NOT NULL DEFAULT 1.0,
    processed_events_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS telemetry (
    reading_id BIGSERIAL PRIMARY KEY,
    shipment_id VARCHAR(32) NOT NULL REFERENCES shipments(shipment_id),
    source VARCHAR(16) NOT NULL,
    sensor_id VARCHAR(32),
    measurement_ts_utc TIMESTAMP NOT NULL,
    recorded_ts_utc TIMESTAMP NOT NULL,
    temp_c DOUBLE PRECISION,
    humidity_pct DOUBLE PRECISION,
    ambient_c DOUBLE PRECISION,
    compressor_util_pct DOUBLE PRECISION,
    door_open INTEGER,
    refrigeration_status VARCHAR(32),
    speed_kmph DOUBLE PRECISION,
    shipment_status VARCHAR(32),
    quality_flags_json TEXT,
    simulation_run_id VARCHAR(64) NOT NULL DEFAULT 'historical',
    UNIQUE (shipment_id, source, measurement_ts_utc, simulation_run_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id BIGSERIAL PRIMARY KEY,
    shipment_id VARCHAR(32) NOT NULL REFERENCES shipments(shipment_id),
    prediction_ts_utc TIMESTAMP NOT NULL,
    measurement_ts_utc TIMESTAMP NOT NULL,
    model_version VARCHAR(64) NOT NULL,
    excursion_probability DOUBLE PRECISION,
    risk_percentage DOUBLE PRECISION,
    anomaly_score DOUBLE PRECISION,
    anomaly_types_json TEXT,
    operational_severity VARCHAR(32) NOT NULL,
    data_reliability VARCHAR(32) NOT NULL,
    actual_excursion_flag INTEGER NOT NULL DEFAULT 0,
    excursion_conflict_flag INTEGER NOT NULL DEFAULT 0,
    lower_temp_guardrail_flag INTEGER NOT NULL DEFAULT 0,
    contributing_factors_json TEXT,
    recommended_action TEXT,
    source VARCHAR(32) NOT NULL DEFAULT 'live',
    simulation_run_id VARCHAR(64) NOT NULL DEFAULT 'historical',
    UNIQUE (shipment_id, prediction_ts_utc, measurement_ts_utc, source, simulation_run_id)
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id VARCHAR(32) PRIMARY KEY,
    shipment_id VARCHAR(32) NOT NULL REFERENCES shipments(shipment_id),
    vehicle_id VARCHAR(32) NOT NULL,
    equipment_id VARCHAR(32) NOT NULL REFERENCES equipment(equipment_id),
    alert_type VARCHAR(64) NOT NULL,
    severity VARCHAR(32) NOT NULL,
    source VARCHAR(32) NOT NULL,
    created_ts_utc TIMESTAMP NOT NULL,
    last_updated_ts_utc TIMESTAMP NOT NULL,
    predicted_risk_pct DOUBLE PRECISION,
    anomaly_score DOUBLE PRECISION,
    current_temperature DOUBLE PRECISION,
    current_status VARCHAR(32) NOT NULL,
    assigned_operator VARCHAR(64),
    ack_deadline_ts_utc TIMESTAMP NOT NULL,
    escalation_status VARCHAR(128) NOT NULL DEFAULT 'Not Escalated',
    escalation_level INTEGER NOT NULL DEFAULT 0,
    explanation TEXT,
    recommended_action TEXT,
    resolution_ts_utc TIMESTAMP,
    closure_ts_utc TIMESTAMP,
    simulation_run_id VARCHAR(64)
);

CREATE TABLE IF NOT EXISTS alert_history (
    action_id BIGSERIAL PRIMARY KEY,
    alert_id VARCHAR(32) NOT NULL REFERENCES alerts(alert_id),
    action_type VARCHAR(64) NOT NULL,
    previous_status VARCHAR(32),
    new_status VARCHAR(32) NOT NULL,
    performed_by VARCHAR(64) NOT NULL,
    action_ts_utc TIMESTAMP NOT NULL,
    investigation_notes TEXT,
    corrective_action TEXT,
    change_summary TEXT,
    UNIQUE (alert_id, action_type, action_ts_utc, performed_by)
);

CREATE TABLE IF NOT EXISTS historical_carrier_incidents (
    carrier_alert_id VARCHAR(32) PRIMARY KEY,
    carrier_ref VARCHAR(32) NOT NULL,
    shipment_id VARCHAR(32) NOT NULL REFERENCES shipments(shipment_id),
    vehicle_id VARCHAR(32) NOT NULL,
    equipment_id VARCHAR(32) NOT NULL REFERENCES equipment(equipment_id),
    event_ts_utc TIMESTAMP NOT NULL,
    reported_ts_utc TIMESTAMP NOT NULL,
    event_type VARCHAR(64) NOT NULL,
    incident_category VARCHAR(64) NOT NULL,
    event_details TEXT,
    severity VARCHAR(32) NOT NULL,
    carrier_action TEXT,
    carrier_alert_status VARCHAR(32) NOT NULL,
    in_telemetry_window INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS incident_links (
    link_id BIGSERIAL PRIMARY KEY,
    canonical_incident_id VARCHAR(64) NOT NULL UNIQUE,
    reconciliation_status VARCHAR(32) NOT NULL,
    shipment_id VARCHAR(32) NOT NULL REFERENCES shipments(shipment_id),
    equipment_id VARCHAR(32) NOT NULL REFERENCES equipment(equipment_id),
    incident_category VARCHAR(64) NOT NULL,
    s1_alert_id VARCHAR(32) REFERENCES alerts(alert_id),
    s2_carrier_alert_id VARCHAR(32) REFERENCES historical_carrier_incidents(carrier_alert_id),
    status_conflict_flag INTEGER NOT NULL DEFAULT 0,
    severity_conflict_flag INTEGER NOT NULL DEFAULT 0,
    time_diff_min DOUBLE PRECISION
);

CREATE TABLE IF NOT EXISTS users (
    user_id BIGSERIAL PRIMARY KEY,
    username VARCHAR(64) NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role VARCHAR(32) NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);
