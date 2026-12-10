import logging
import os
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import psycopg2
from dotenv import load_dotenv

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SYDNEY_TZ = ZoneInfo("Australia/Sydney")
DEFAULT_OUTPUT_PATH = Path("data/features.parquet")

FEATURE_QUERY = """
WITH base AS (
    SELECT
        o.feed_timestamp_utc,
        o.trip_id,
        COALESCE(
            o.start_date,
            (o.feed_timestamp_utc AT TIME ZONE 'Australia/Sydney')::date
        ) AS service_date,
        COALESCE(r.route_short_name, o.route_id, 'UNKNOWN') AS line_name,
        o.stop_id,
        s.stop_name,
        s.stop_lat,
        s.stop_lon,
        o.arrival_delay_sec,
        o.predicted_arrival_utc,
        EXTRACT(
            EPOCH FROM (o.predicted_arrival_utc - o.feed_timestamp_utc)
        ) AS horizon_sec
    FROM trip_stop_observations o
    LEFT JOIN stops s ON o.stop_id = s.stop_id
    LEFT JOIN routes r ON o.route_id = r.route_id
    WHERE o.arrival_delay_sec IS NOT NULL
      AND o.predicted_arrival_utc IS NOT NULL
),
realized_arrivals AS (
    SELECT DISTINCT ON (trip_id, service_date, stop_id)
        trip_id,
        service_date,
        stop_id,
        arrival_delay_sec AS target_delay_sec,
        feed_timestamp_utc AS realized_timestamp_utc
    FROM base
    WHERE horizon_sec BETWEEN -120 AND 180
    ORDER BY
        trip_id,
        service_date,
        stop_id,
        ABS(horizon_sec) ASC,
        feed_timestamp_utc DESC
),
line_snapshot_stats AS (
    SELECT
        line_name,
        feed_timestamp_utc,
        AVG(trip_avg_delay) AS snapshot_line_mean_delay,
        MAX(trip_avg_delay) AS snapshot_line_max_delay,
        COUNT(*) AS active_trips_on_line
    FROM (
        SELECT
            line_name,
            feed_timestamp_utc,
            trip_id,
            AVG(arrival_delay_sec) AS trip_avg_delay
        FROM base
        WHERE horizon_sec BETWEEN -120 AND 1800
        GROUP BY line_name, feed_timestamp_utc, trip_id
    ) per_trip
    GROUP BY line_name, feed_timestamp_utc
),
line_rolling_stats AS (
    SELECT
        line_name,
        feed_timestamp_utc,
        AVG(snapshot_line_mean_delay) OVER (
            PARTITION BY line_name
            ORDER BY feed_timestamp_utc
            RANGE BETWEEN INTERVAL '15 minutes' PRECEDING AND CURRENT ROW
        ) AS line_mean_delay_15m,
        MAX(snapshot_line_max_delay) OVER (
            PARTITION BY line_name
            ORDER BY feed_timestamp_utc
            RANGE BETWEEN INTERVAL '15 minutes' PRECEDING AND CURRENT ROW
        ) AS line_max_delay_15m,
        active_trips_on_line
    FROM line_snapshot_stats
),
stop_snapshot_stats AS (
    SELECT
        stop_id,
        feed_timestamp_utc,
        AVG(arrival_delay_sec) AS snapshot_stop_mean_delay
    FROM base
    WHERE horizon_sec BETWEEN -120 AND 900
    GROUP BY stop_id, feed_timestamp_utc
),
stop_rolling_stats AS (
    SELECT
        stop_id,
        feed_timestamp_utc,
        AVG(snapshot_stop_mean_delay) OVER (
            PARTITION BY stop_id
            ORDER BY feed_timestamp_utc
            RANGE BETWEEN INTERVAL '15 minutes' PRECEDING AND CURRENT ROW
        ) AS stop_mean_delay_15m
    FROM stop_snapshot_stats
),
trip_stop_history AS (
    SELECT
        b.*,
        FIRST_VALUE(b.arrival_delay_sec) OVER (
            PARTITION BY b.trip_id, b.service_date, b.stop_id
            ORDER BY b.feed_timestamp_utc
            RANGE BETWEEN INTERVAL '10 minutes' PRECEDING AND CURRENT ROW
        ) AS delay_10m_ago_sec
    FROM base b
)
SELECT
    t.feed_timestamp_utc,
    t.trip_id,
    t.service_date,
    t.line_name,
    t.stop_id,
    t.stop_name,
    t.stop_lat,
    t.stop_lon,
    t.horizon_sec,
    t.arrival_delay_sec AS current_delay_sec,
    (t.arrival_delay_sec - t.delay_10m_ago_sec) AS delay_change_10m_sec,
    lr.line_mean_delay_15m,
    lr.line_max_delay_15m,
    lr.active_trips_on_line,
    sr.stop_mean_delay_15m,
    ra.target_delay_sec
FROM trip_stop_history t
JOIN realized_arrivals ra
  ON t.trip_id = ra.trip_id
 AND t.service_date = ra.service_date
 AND t.stop_id = ra.stop_id
 AND ra.realized_timestamp_utc > t.feed_timestamp_utc
LEFT JOIN line_rolling_stats lr
  ON t.line_name = lr.line_name
 AND t.feed_timestamp_utc = lr.feed_timestamp_utc
LEFT JOIN stop_rolling_stats sr
  ON t.stop_id = sr.stop_id
 AND t.feed_timestamp_utc = sr.feed_timestamp_utc
WHERE t.horizon_sec BETWEEN 900 AND 1800
ORDER BY t.feed_timestamp_utc ASC;
"""


def fetch_raw_feature_frame(database_url: str) -> pd.DataFrame:
    """Query leakage-free features and realized targets from PostgreSQL."""
    connection = psycopg2.connect(database_url)
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute(FEATURE_QUERY)
            rows = cursor.fetchall()
            column_names = []
            if cursor.description is not None:
                for col in cursor.description:
                    column_names.append(col[0])
    finally:
        connection.close()

    return pd.DataFrame(rows, columns=column_names)

NUMERIC_COLUMNS = [
    "stop_lat",
    "stop_lon",
    "horizon_sec",
    "current_delay_sec",
    "delay_change_10m_sec",
    "line_mean_delay_15m",
    "line_max_delay_15m",
    "active_trips_on_line",
    "stop_mean_delay_15m",
    "target_delay_sec",
]

def add_calendar_features(df: pd.DataFrame) -> pd.DataFrame:
    """Derive Sydney local-time features without mutating the input DataFrame."""
    enriched = df.copy()
    if enriched.empty:
        return enriched

    for col in NUMERIC_COLUMNS:
        if col in enriched.columns:
            enriched[col] = pd.to_numeric(enriched[col], errors="coerce")

    local_timestamps = pd.to_datetime(
        enriched["feed_timestamp_utc"],
        utc=True,
    ).dt.tz_convert(SYDNEY_TZ)

    enriched["hour_sydney"] = local_timestamps.dt.hour
    enriched["minute_sydney"] = local_timestamps.dt.minute
    enriched["day_of_week"] = local_timestamps.dt.day_of_week
    enriched["horizon_min"] = enriched["horizon_sec"] / 60.0

    is_weekend_flags: list[int] = []
    is_peak_flags: list[int] = []

    for day_idx, hour in zip(
        enriched["day_of_week"],
        enriched["hour_sydney"],
        strict=True,
    ):
        if day_idx >= 5:
            is_weekend_flags.append(1)
            is_peak_flags.append(0)
        else:
            is_weekend_flags.append(0)
            in_morning_peak = 7 <= hour <= 9
            in_evening_peak = 16 <= hour <= 18
            if in_morning_peak or in_evening_peak:
                is_peak_flags.append(1)
            else:
                is_peak_flags.append(0)

    enriched["is_weekend"] = is_weekend_flags
    enriched["is_peak_hour"] = is_peak_flags

    # Fill missing stop-level rolling average with the line-level average
    enriched["stop_mean_delay_15m"] = enriched["stop_mean_delay_15m"].fillna(
        enriched["line_mean_delay_15m"]
    )
    enriched["delay_delta_target_sec"] = (
        enriched["target_delay_sec"] - enriched["current_delay_sec"]
    )

    return enriched


def build_and_save_dataset(
    database_url: str,
    output_path: Path = DEFAULT_OUTPUT_PATH,
) -> pd.DataFrame:
    """Build the training feature table and export it to Parquet."""
    raw_df = fetch_raw_feature_frame(database_url)
    feature_df = add_calendar_features(raw_df)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    feature_df.to_parquet(output_path, index=False)

    if feature_df.empty:
        logger.warning(
            "0 labelled rows built. Collect at least 20+ minutes of snapshots "
            "so trains observed 15-30 minutes ahead actually reach their stops."
        )
        return feature_df

    baseline_mae = (
        feature_df["target_delay_sec"] - feature_df["current_delay_sec"]
    ).abs().mean()
    unique_trips = feature_df["trip_id"].nunique()

    logger.info(
        "Saved %d feature rows (%d unique trips) to %s | Persistence baseline MAE: %.2f sec",
        len(feature_df),
        unique_trips,
        output_path,
        baseline_mae,
    )
    return feature_df


def main() -> None:
    database_url = os.environ["DATABASE_URL"]
    build_and_save_dataset(database_url)


if __name__ == "__main__":
    main()