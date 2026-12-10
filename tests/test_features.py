from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd

from src.features.build_features import add_calendar_features


def test_add_calendar_features_handles_decimals_and_sydney_peak() -> None:
    # 2026-12-09 05:30:00 UTC is 2026-12-09 16:30:00 AEDT (Wednesday evening peak)
    # 2026-12-12 05:30:00 UTC is 2026-12-12 16:30:00 AEDT (Saturday, weekend)
    raw_df = pd.DataFrame(
        [
            {
                "feed_timestamp_utc": datetime(2026, 12, 9, 5, 30, tzinfo=UTC),
                "trip_id": "TRIP_1",
                "line_name": "T1",
                "stop_id": "2000333",
                "stop_lat": Decimal("-33.8832"),
                "stop_lon": Decimal("151.2067"),
                "horizon_sec": Decimal("1200.0"),
                "current_delay_sec": Decimal(120),
                "delay_change_10m_sec": Decimal(30),
                "line_mean_delay_15m": Decimal("90.5"),
                "line_max_delay_15m": Decimal("300.0"),
                "active_trips_on_line": 24,
                "stop_mean_delay_15m": None,
                "target_delay_sec": Decimal(180),
            },
            {
                "feed_timestamp_utc": datetime(2026, 12, 12, 5, 30, tzinfo=UTC),
                "trip_id": "TRIP_2",
                "line_name": "T4",
                "stop_id": "2000334",
                "stop_lat": Decimal("-33.8832"),
                "stop_lon": Decimal("151.2067"),
                "horizon_sec": Decimal("900.0"),
                "current_delay_sec": Decimal(60),
                "delay_change_10m_sec": Decimal(0),
                "line_mean_delay_15m": Decimal("45.0"),
                "line_max_delay_15m": Decimal("120.0"),
                "active_trips_on_line": 12,
                "stop_mean_delay_15m": Decimal("50.0"),
                "target_delay_sec": Decimal(30),
            },
        ]
    )

    result = add_calendar_features(raw_df)

    # Row 0: Wednesday 16:30 AEDT -> peak weekday, missing stop avg falls back to line avg
    assert result.loc[0, "hour_sydney"] == 16
    assert result.loc[0, "is_weekend"] == 0
    assert result.loc[0, "is_peak_hour"] == 1
    assert result.loc[0, "horizon_min"] == 20.0
    assert result.loc[0, "stop_mean_delay_15m"] == 90.5
    assert result.loc[0, "delay_delta_target_sec"] == 60.0

    # Row 1: Saturday 16:30 AEDT -> weekend, not peak
    assert result.loc[1, "is_weekend"] == 1
    assert result.loc[1, "is_peak_hour"] == 0
    assert result.loc[1, "stop_mean_delay_15m"] == 50.0
    assert result.loc[1, "delay_delta_target_sec"] == -30.0


def test_add_calendar_features_empty_dataframe() -> None:
    empty_df = pd.DataFrame()
    result = add_calendar_features(empty_df)
    assert result.empty