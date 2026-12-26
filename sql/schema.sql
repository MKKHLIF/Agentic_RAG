-- Schema for the HTTP Status Codes & Incident Logs database (SQLite)
-- 3 relational tables with foreign keys, coherent with the RFC corpus (6585, 7538, 7725)

PRAGMA foreign_keys = ON;

DROP TABLE IF EXISTS incident_logs;
DROP TABLE IF EXISTS services;
DROP TABLE IF EXISTS status_codes;

CREATE TABLE status_codes (
    code            INTEGER PRIMARY KEY,
    reason_phrase   TEXT NOT NULL,
    category        TEXT NOT NULL CHECK (category IN ('2xx', '3xx', '4xx', '5xx')),
    rfc_ref         TEXT NOT NULL,
    retryable       INTEGER NOT NULL CHECK (retryable IN (0, 1)),
    description     TEXT NOT NULL
);

CREATE TABLE services (
    service_id      INTEGER PRIMARY KEY,
    name            TEXT NOT NULL UNIQUE,
    team            TEXT NOT NULL,
    environment     TEXT NOT NULL CHECK (environment IN ('prod', 'staging')),
    sla_target_pct  REAL NOT NULL CHECK (sla_target_pct > 0 AND sla_target_pct <= 100)
);

CREATE TABLE incident_logs (
    log_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    service_id      INTEGER NOT NULL,
    status_code     INTEGER NOT NULL,
    occurred_at     TEXT NOT NULL, -- ISO date YYYY-MM-DD
    request_count   INTEGER NOT NULL CHECK (request_count >= 0),
    avg_latency_ms  REAL NOT NULL CHECK (avg_latency_ms >= 0),
    resolution_note TEXT,
    FOREIGN KEY (service_id) REFERENCES services(service_id),
    FOREIGN KEY (status_code) REFERENCES status_codes(code)
);

CREATE INDEX idx_incident_service ON incident_logs(service_id);
CREATE INDEX idx_incident_code ON incident_logs(status_code);
CREATE INDEX idx_incident_date ON incident_logs(occurred_at);
