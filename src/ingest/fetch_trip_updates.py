import logging
import os
import time
from datetime import UTC, date, datetime

import psycopg2
import requests
from dotenv import load_dotenv
from google.protobuf.message import DecodeError
from google.transit import gtfs_realtime_pb2
from psycopg2.extras import execute_values

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SYDNEY_TRAINS_TRIP_UPDATES_URL = (
    "https://api.transport.nsw.gov.au/v2/gtfs/realtime/sydneytrains"
)


def fetch_feed(api_key: str, timeout_sec: int = 20) -> gtfs_realtime_pb2.FeedMessage:
    """Fetch and decode the live Sydney Trains GTFS-Realtime protobuf feed."""
    headers = {
        "Authorization": f"apikey {api_key}",
        "Accept": "application/x-google-protobuf",
    }
    response = requests.get(
        SYDNEY_TRAINS_TRIP_UPDATES_URL,
        headers=headers,
        timeout=timeout_sec,
    )
    response.raise_for_status()

    feed = gtfs_realtime_pb2.FeedMessage()
    feed.ParseFromString(response.content)
    return feed


def parse_start_date(raw_date: str) -> date | None:
    """Convert GTFS YYYYMMDD string to a Python date object."""
    if not raw_date or len(raw_date) != 8:
        return None
    try:
        return datetime.strptime(raw_date, "%Y%m%d").date()
    except ValueError:
        return None


def extract_rows(feed: gtfs_realtime_pb2.FeedMessage) -> list[tuple]:
    """Flatten protobuf TripUpdate entities into database-ready tuples."""
    feed_ts = datetime.fromtimestamp(feed.header.timestamp, tz=UTC)
    rows: list[tuple] = []

    for entity in feed.entity:
        if not entity.HasField("trip_update"):
            continue

        trip_update = entity.trip_update
        trip_id = trip_update.trip.trip_id
        route_id = trip_update.trip.route_id or None
        start_date = parse_start_date(trip_update.trip.start_date)

        for stop_update in trip_update.stop_time_update:
            if not stop_update.stop_id:
                continue

            stop_sequence = None
            if stop_update.HasField("stop_sequence"):
                stop_sequence = stop_update.stop_sequence

            arrival_delay = None
            predicted_arrival = None
            if stop_update.HasField("arrival"):
                if stop_update.arrival.HasField("delay"):
                    arrival_delay = stop_update.arrival.delay
                if stop_update.arrival.HasField("time"):
                    predicted_arrival = datetime.fromtimestamp(
                        stop_update.arrival.time,
                        tz=UTC,
                    )

            departure_delay = None
            if (
                stop_update.HasField("departure")
                and stop_update.departure.HasField("delay")
            ):
                departure_delay = stop_update.departure.delay

            # Keep only records that contain at least one delay observation
            if arrival_delay is None and departure_delay is None:
                continue

            row = (
                feed_ts,
                trip_id,
                route_id,
                start_date,
                stop_sequence,
                stop_update.stop_id,
                arrival_delay,
                departure_delay,
                predicted_arrival,
                stop_update.schedule_relationship,
            )
            rows.append(row)

    return rows


def insert_rows(database_url: str, rows: list[tuple], batch_size: int = 1000) -> int:
    """Batch insert observations into PostgreSQL, returning exact inserted count."""
    if not rows:
        return 0

    insert_sql = """
        INSERT INTO trip_stop_observations (
            feed_timestamp_utc,
            trip_id,
            route_id,
            start_date,
            stop_sequence,
            stop_id,
            arrival_delay_sec,
            departure_delay_sec,
            predicted_arrival_utc,
            schedule_relationship
        )
        VALUES %s
        ON CONFLICT (feed_timestamp_utc, trip_id, stop_id) DO NOTHING;
    """

    total_inserted = 0
    connection = psycopg2.connect(database_url)
    try:
        with connection, connection.cursor() as cursor:
            for start_idx in range(0, len(rows), batch_size):
                batch = rows[start_idx : start_idx + batch_size]
                execute_values(cursor, insert_sql, batch, page_size=batch_size)
                if cursor.rowcount > 0:
                    total_inserted += cursor.rowcount
    finally:
        connection.close()

    return total_inserted


def run_polling_loop(poll_interval_sec: int = 120) -> None:
    """Continuously poll the TfNSW API and persist observations."""
    api_key = os.environ["TFNSW_API_KEY"]
    database_url = os.environ["DATABASE_URL"]

    logger.info("Starting Sydney Trains ingestion worker (interval=%ss)", poll_interval_sec)

    while True:
        try:
            feed = fetch_feed(api_key)
            rows = extract_rows(feed)
            inserted = insert_rows(database_url, rows)
            logger.info(
                "Feed ts=%s | extracted=%d | inserted=%d",
                feed.header.timestamp,
                len(rows),
                inserted,
            )
        except requests.RequestException as exc:
            logger.error("HTTP request failed: %s", exc)
        except DecodeError as exc:
            logger.error("Protobuf decode failed (truncated payload): %s", exc)
        except psycopg2.Error as exc:
            logger.error("PostgreSQL write failed: %s", exc)

        time.sleep(poll_interval_sec)


if __name__ == "__main__":
    run_polling_loop(poll_interval_sec=120)