import csv
import io
import logging
import os
import zipfile

import psycopg2
import requests
from dotenv import load_dotenv
from psycopg2.extras import execute_values

load_dotenv()

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

SYDNEY_TRAINS_STATIC_GTFS_URL = (
    "https://api.transport.nsw.gov.au/v1/gtfs/schedule/sydneytrains"
)


def download_gtfs_zip(api_key: str, timeout_sec: int = 60) -> bytes:
    """Download the static Sydney Trains GTFS zip bundle into memory."""
    headers = {
        "Authorization": f"apikey {api_key}",
    }
    response = requests.get(
        SYDNEY_TRAINS_STATIC_GTFS_URL,
        headers=headers,
        timeout=timeout_sec,
    )
    response.raise_for_status()
    return response.content


def parse_optional_float(raw_value: str | None) -> float | None:
    """Convert a CSV numeric string to float, or None if blank."""
    if raw_value is None:
        return None
    cleaned_value = raw_value.strip()
    if cleaned_value == "":
        return None
    return float(cleaned_value)


def parse_optional_text(raw_value: str | None) -> str | None:
    """Strip whitespace from text fields and return None if blank."""
    if raw_value is None:
        return None
    cleaned_value = raw_value.strip()
    if cleaned_value == "":
        return None
    return cleaned_value


def extract_routes(archive: zipfile.ZipFile) -> list[tuple]:
    """Parse routes.txt from the GTFS zip into database tuples."""
    route_rows: list[tuple] = []

    with archive.open("routes.txt") as binary_file:
        text_stream = io.TextIOWrapper(binary_file, encoding="utf-8-sig")
        reader = csv.DictReader(text_stream)

        for record in reader:
            route_id = parse_optional_text(record.get("route_id"))
            if route_id is None:
                continue

            route_short_name = parse_optional_text(record.get("route_short_name"))
            route_long_name = parse_optional_text(record.get("route_long_name"))

            route_rows.append((route_id, route_short_name, route_long_name))

    return route_rows


def extract_stops(archive: zipfile.ZipFile) -> list[tuple]:
    """Parse stops.txt from the GTFS zip into database tuples."""
    stop_rows: list[tuple] = []

    with archive.open("stops.txt") as binary_file:
        text_stream = io.TextIOWrapper(binary_file, encoding="utf-8-sig")
        reader = csv.DictReader(text_stream)

        for record in reader:
            stop_id = parse_optional_text(record.get("stop_id"))
            stop_name = parse_optional_text(record.get("stop_name"))
            if stop_id is None or stop_name is None:
                continue

            stop_lat = parse_optional_float(record.get("stop_lat"))
            stop_lon = parse_optional_float(record.get("stop_lon"))
            parent_station = parse_optional_text(record.get("parent_station"))

            stop_rows.append(
                (stop_id, stop_name, stop_lat, stop_lon, parent_station)
            )

    return stop_rows


def upsert_reference_tables(
    database_url: str,
    route_rows: list[tuple],
    stop_rows: list[tuple],
) -> None:
    """Insert or update static routes and stops in PostgreSQL."""
    routes_sql = """
        INSERT INTO routes (route_id, route_short_name, route_long_name)
        VALUES %s
        ON CONFLICT (route_id) DO UPDATE SET
            route_short_name = EXCLUDED.route_short_name,
            route_long_name = EXCLUDED.route_long_name;
    """

    stops_sql = """
        INSERT INTO stops (stop_id, stop_name, stop_lat, stop_lon, parent_station)
        VALUES %s
        ON CONFLICT (stop_id) DO UPDATE SET
            stop_name = EXCLUDED.stop_name,
            stop_lat = EXCLUDED.stop_lat,
            stop_lon = EXCLUDED.stop_lon,
            parent_station = EXCLUDED.parent_station;
    """

    connection = psycopg2.connect(database_url)
    try:
        with connection, connection.cursor() as cursor:
            if route_rows:
                execute_values(cursor, routes_sql, route_rows, page_size=1000)
            if stop_rows:
                execute_values(cursor, stops_sql, stop_rows, page_size=1000)
    finally:
        connection.close()


def main() -> None:
    api_key = os.environ["TFNSW_API_KEY"]
    database_url = os.environ["DATABASE_URL"]

    logger.info("Downloading Sydney Trains static GTFS bundle...")
    zip_bytes = download_gtfs_zip(api_key)

    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as archive:
        route_rows = extract_routes(archive)
        stop_rows = extract_stops(archive)

    upsert_reference_tables(database_url, route_rows, stop_rows)
    logger.info(
        "Loaded static GTFS tables | routes=%d | stops=%d",
        len(route_rows),
        len(stop_rows),
    )


if __name__ == "__main__":
    main()