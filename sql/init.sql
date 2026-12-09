-- Static reference tables populated from TfNSW "Timetables - For Realtime v2"
CREATE TABLE IF NOT EXISTS routes (
    route_id TEXT PRIMARY KEY,
    route_short_name TEXT,
    route_long_name TEXT
);

CREATE TABLE IF NOT EXISTS stops (
    stop_id TEXT PRIMARY KEY,
    stop_name TEXT NOT NULL,
    stop_lat DOUBLE PRECISION,
    stop_lon DOUBLE PRECISION,
    parent_station TEXT
);

-- Live snapshot observations polled from GTFS-Realtime v2 Trip Updates
CREATE TABLE IF NOT EXISTS trip_stop_observations (
    feed_timestamp_utc TIMESTAMPTZ NOT NULL,
    trip_id TEXT NOT NULL,
    route_id TEXT,
    start_date DATE,
    stop_sequence INTEGER,
    stop_id TEXT NOT NULL,
    arrival_delay_sec INTEGER,
    departure_delay_sec INTEGER,
    predicted_arrival_utc TIMESTAMPTZ,
    schedule_relationship SMALLINT,
    PRIMARY KEY (feed_timestamp_utc, trip_id, stop_id)
);

-- Indexes tuned for feature engineering (upstream stop lookbacks and route-time queries)
CREATE INDEX IF NOT EXISTS idx_obs_stop_time
    ON trip_stop_observations (stop_id, feed_timestamp_utc DESC);

CREATE INDEX IF NOT EXISTS idx_obs_route_time
    ON trip_stop_observations (route_id, feed_timestamp_utc DESC);

CREATE INDEX IF NOT EXISTS idx_obs_trip_stop
    ON trip_stop_observations (trip_id, stop_id, feed_timestamp_utc DESC);