CREATE TABLE IF NOT EXISTS pc_stations (
    id SERIAL PRIMARY KEY,
    station_code VARCHAR(32) UNIQUE NOT NULL,
    zone VARCHAR(64) NOT NULL,
    is_active BOOLEAN NOT NULL DEFAULT TRUE
);

CREATE TABLE IF NOT EXISTS occupancy_observations (
    id BIGSERIAL PRIMARY KEY,
    station_id INTEGER NOT NULL REFERENCES pc_stations(id),
    observed_at TIMESTAMPTZ NOT NULL,
    is_occupied BOOLEAN NOT NULL,
    source VARCHAR(32) NOT NULL
);

CREATE TABLE IF NOT EXISTS pos_sessions (
    id BIGSERIAL PRIMARY KEY,
    external_id VARCHAR(128) UNIQUE NOT NULL,
    station_code VARCHAR(32),
    started_at TIMESTAMPTZ NOT NULL,
    ended_at TIMESTAMPTZ,
    amount NUMERIC(12, 2),
    source VARCHAR(32) NOT NULL DEFAULT 'senet_csv'
);
