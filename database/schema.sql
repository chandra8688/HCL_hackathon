-- Cold Chain Monitoring & Predictive Alert Management System
-- SQLite Demonstration Schema (Foreign Keys enabled at connection time)

CREATE TABLE IF NOT EXISTS products (
    product_id TEXT PRIMARY KEY,
    product_name TEXT NOT NULL UNIQUE,
    default_min_c REAL NOT NULL,
    default_max_c REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS equipment (
    equipment_id TEXT PRIMARY KEY,
    vehicle_id TEXT NOT NULL UNIQUE,
    equipment_info TEXT
);

CREATE TABLE IF NOT EXISTS shipments (
    shipment_id TEXT PRIMARY KEY,
    carrier_ref TEXT NOT NULL UNIQUE,
    product_id TEXT NOT NULL REFERENCES products(product_id),
    vehicle_id TEXT NOT NULL,
    equipment_id TEXT NOT NULL REFERENCES equipment(equipment_id),
    min_c REAL NOT NULL,
    max_c REAL NOT NULL,
    start_time_utc TEXT NOT NULL,
    delivery_time_utc TEXT,
    shipment_status TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS simulation_runs (
    simulation_run_id TEXT PRIMARY KEY,
    start_time_utc TEXT NOT NULL,
    current_sim_ts_utc TEXT NOT NULL,
    playback_state TEXT NOT NULL,
    selected_scenario TEXT,
    selected_shipment_id TEXT,
    playback_speed REAL NOT NULL DEFAULT 1.0,
    processed_events_count INTEGER NOT NULL DEFAULT 0
);

CREATE TABLE IF NOT EXISTS telemetry (
    reading_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shipment_id TEXT NOT NULL REFERENCES shipments(shipment_id),
    source TEXT NOT NULL,
    sensor_id TEXT,
    measurement_ts_utc TEXT NOT NULL,
    recorded_ts_utc TEXT NOT NULL,
    temp_c REAL,
    humidity_pct REAL,
    ambient_c REAL,
    compressor_util_pct REAL,
    door_open INTEGER,
    refrigeration_status TEXT,
    speed_kmph REAL,
    shipment_status TEXT,
    quality_flags_json TEXT,
    simulation_run_id TEXT NOT NULL DEFAULT 'historical',
    UNIQUE (shipment_id, source, measurement_ts_utc, simulation_run_id)
);

CREATE TABLE IF NOT EXISTS predictions (
    prediction_id INTEGER PRIMARY KEY AUTOINCREMENT,
    shipment_id TEXT NOT NULL REFERENCES shipments(shipment_id),
    prediction_ts_utc TEXT NOT NULL,
    measurement_ts_utc TEXT NOT NULL,
    model_version TEXT NOT NULL,
    excursion_probability REAL,
    risk_percentage REAL,
    anomaly_score REAL,
    anomaly_types_json TEXT,
    operational_severity TEXT NOT NULL,
    data_reliability TEXT NOT NULL,
    actual_excursion_flag INTEGER NOT NULL DEFAULT 0,
    excursion_conflict_flag INTEGER NOT NULL DEFAULT 0,
    lower_temp_guardrail_flag INTEGER NOT NULL DEFAULT 0,
    contributing_factors_json TEXT,
    recommended_action TEXT,
    source TEXT NOT NULL DEFAULT 'live',
    simulation_run_id TEXT NOT NULL DEFAULT 'historical',
    UNIQUE (shipment_id, prediction_ts_utc, measurement_ts_utc, source, simulation_run_id)
);

CREATE TABLE IF NOT EXISTS alerts (
    alert_id TEXT PRIMARY KEY,
    shipment_id TEXT NOT NULL REFERENCES shipments(shipment_id),
    vehicle_id TEXT NOT NULL,
    equipment_id TEXT NOT NULL REFERENCES equipment(equipment_id),
    alert_type TEXT NOT NULL,
    severity TEXT NOT NULL,
    source TEXT NOT NULL,
    created_ts_utc TEXT NOT NULL,
    last_updated_ts_utc TEXT NOT NULL,
    predicted_risk_pct REAL,
    anomaly_score REAL,
    current_temperature REAL,
    current_status TEXT NOT NULL,
    assigned_operator TEXT,
    ack_deadline_ts_utc TEXT NOT NULL,
    escalation_status TEXT NOT NULL DEFAULT 'Not Escalated',
    escalation_level INTEGER NOT NULL DEFAULT 0,
    explanation TEXT,
    recommended_action TEXT,
    resolution_ts_utc TEXT,
    closure_ts_utc TEXT,
    simulation_run_id TEXT
);

CREATE TABLE IF NOT EXISTS alert_history (
    action_id INTEGER PRIMARY KEY AUTOINCREMENT,
    alert_id TEXT NOT NULL REFERENCES alerts(alert_id),
    action_type TEXT NOT NULL,
    previous_status TEXT,
    new_status TEXT NOT NULL,
    performed_by TEXT NOT NULL,
    action_ts_utc TEXT NOT NULL,
    investigation_notes TEXT,
    corrective_action TEXT,
    change_summary TEXT,
    UNIQUE (alert_id, action_type, action_ts_utc, performed_by)
);

CREATE TABLE IF NOT EXISTS historical_carrier_incidents (
    carrier_alert_id TEXT PRIMARY KEY,
    carrier_ref TEXT NOT NULL,
    shipment_id TEXT NOT NULL REFERENCES shipments(shipment_id),
    vehicle_id TEXT NOT NULL,
    equipment_id TEXT NOT NULL REFERENCES equipment(equipment_id),
    event_ts_utc TEXT NOT NULL,
    reported_ts_utc TEXT NOT NULL,
    event_type TEXT NOT NULL,
    incident_category TEXT NOT NULL,
    event_details TEXT,
    severity TEXT NOT NULL,
    carrier_action TEXT,
    carrier_alert_status TEXT NOT NULL,
    in_telemetry_window INTEGER NOT NULL DEFAULT 1
);

CREATE TABLE IF NOT EXISTS incident_links (
    link_id INTEGER PRIMARY KEY AUTOINCREMENT,
    canonical_incident_id TEXT NOT NULL UNIQUE,
    reconciliation_status TEXT NOT NULL,
    shipment_id TEXT NOT NULL REFERENCES shipments(shipment_id),
    equipment_id TEXT NOT NULL REFERENCES equipment(equipment_id),
    incident_category TEXT NOT NULL,
    s1_alert_id TEXT REFERENCES alerts(alert_id),
    s2_carrier_alert_id TEXT REFERENCES historical_carrier_incidents(carrier_alert_id),
    status_conflict_flag INTEGER NOT NULL DEFAULT 0,
    severity_conflict_flag INTEGER NOT NULL DEFAULT 0,
    time_diff_min REAL
);

CREATE TABLE IF NOT EXISTS users (
    user_id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE,
    password_hash TEXT NOT NULL,
    role TEXT NOT NULL,
    active INTEGER NOT NULL DEFAULT 1
);

CREATE INDEX IF NOT EXISTS idx_telemetry_ship ON telemetry(shipment_id, recorded_ts_utc);
CREATE INDEX IF NOT EXISTS idx_predictions_ship_ts ON predictions(shipment_id, prediction_ts_utc);
CREATE INDEX IF NOT EXISTS idx_alerts_ship ON alerts(shipment_id);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(current_status);
CREATE INDEX IF NOT EXISTS idx_alerts_severity ON alerts(severity);
CREATE INDEX IF NOT EXISTS idx_alerts_equip ON alerts(equipment_id);
CREATE INDEX IF NOT EXISTS idx_alerts_created ON alerts(created_ts_utc);
CREATE INDEX IF NOT EXISTS idx_history_alert ON alert_history(alert_id, action_ts_utc);
CREATE INDEX IF NOT EXISTS idx_links_equip ON incident_links(equipment_id);
