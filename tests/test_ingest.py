from datetime import UTC, date, datetime

from google.transit import gtfs_realtime_pb2

from src.ingest.fetch_trip_updates import extract_rows, parse_start_date
from src.ingest.load_static_gtfs import parse_optional_float, parse_optional_text


def test_parse_start_date_valid_and_invalid() -> None:
    assert parse_start_date("20261209") == date(2026, 12, 9)
    assert parse_start_date("") is None
    assert parse_start_date("invalid") is None


def test_parse_optional_helpers() -> None:
    assert parse_optional_float(" -33.8832 ") == -33.8832
    assert parse_optional_float("") is None
    assert parse_optional_float(None) is None

    assert parse_optional_text("  Central Station  ") == "Central Station"
    assert parse_optional_text("   ") is None


def test_extract_rows_handles_missing_stop_sequence_and_skips_empty_delays() -> None:
    feed = gtfs_realtime_pb2.FeedMessage()
    feed.header.gtfs_realtime_version = "2.0"
    feed.header.timestamp = 1796790509

    entity = feed.entity.add()
    entity.id = "entity_1"
    entity.trip_update.trip.trip_id = "TRIP_123"
    entity.trip_update.trip.route_id = "T1"
    entity.trip_update.trip.start_date = "20261209"

    # Stop 1: Valid arrival delay, omitted stop_sequence (matches TfNSW v2 behavior)
    stop_one = entity.trip_update.stop_time_update.add()
    stop_one.stop_id = "2000333"
    stop_one.arrival.delay = 180
    stop_one.arrival.time = 1796791000

    # Stop 2: No arrival or departure delay (should be skipped)
    stop_two = entity.trip_update.stop_time_update.add()
    stop_two.stop_id = "2000334"

    rows = extract_rows(feed)

    assert len(rows) == 1
    row = rows[0]

    assert row[0] == datetime.fromtimestamp(1796790509, tz=UTC)
    assert row[1] == "TRIP_123"
    assert row[2] == "T1"
    assert row[3] == date(2026, 12, 9)
    assert row[4] is None
    assert row[5] == "2000333"
    assert row[6] == 180
    assert row[7] is None
    assert row[8] == datetime.fromtimestamp(1796791000, tz=UTC)