import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any
from zoneinfo import ZoneInfo

import joblib
import pandas as pd
import psycopg2
from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from src.models.train import ALL_FEATURES

load_dotenv()

SYDNEY_TZ = ZoneInfo("Australia/Sydney")
DEFAULT_MODEL_PATH = Path("models/delay_model.joblib")

model_state: dict[str, Any] = {
    "artifact": None,
}

LIVE_FEATURES_QUERY = """
WITH latest_feed AS (
    SELECT MAX(feed_timestamp_utc) AS max_ts
    FROM trip_stop_observations
),
recent_base AS (
    SELECT
        o.feed_timestamp_utc,
        lf.max_ts,
        o.trip_id,
        COALESCE(r.route_short_name, o.route_id, 'UNKNOWN') AS line_name,
        o.stop_id,
        COALESCE(s.stop_name, o.stop_id) AS stop_name,
        o.arrival_delay_sec,
        o.predicted_arrival_utc,
        EXTRACT(
            EPOCH FROM (o.predicted_arrival_utc - o.feed_timestamp_utc)
        ) AS horizon_sec
    FROM trip_stop_observations o
    CROSS JOIN latest_feed lf
    LEFT JOIN stops s ON o.stop_id = s.stop_id
    LEFT JOIN routes r ON o.route_id = r.route_id
    WHERE o.feed_timestamp_utc >= lf.max_ts - INTERVAL '15 minutes'
      AND o.arrival_delay_sec IS NOT NULL
      AND o.predicted_arrival_utc IS NOT NULL
),
line_stats AS (
    SELECT
        line_name,
        AVG(trip_avg_delay) AS line_mean_delay_15m,
        MAX(trip_avg_delay) AS line_max_delay_15m,
        COUNT(DISTINCT CASE WHEN feed_timestamp_utc = max_ts THEN trip_id END)
            AS active_trips_on_line
    FROM (
        SELECT
            line_name,
            feed_timestamp_utc,
            max_ts,
            trip_id,
            AVG(arrival_delay_sec) AS trip_avg_delay
        FROM recent_base
        WHERE horizon_sec BETWEEN -120 AND 1800
        GROUP BY line_name, feed_timestamp_utc, max_ts, trip_id
    ) per_trip
    GROUP BY line_name
),
stop_stats AS (
    SELECT
        stop_id,
        AVG(arrival_delay_sec) AS stop_mean_delay_15m
    FROM recent_base
    WHERE horizon_sec BETWEEN -120 AND 900
    GROUP BY stop_id
),
delay_10m_ago AS (
    SELECT DISTINCT ON (trip_id, stop_id)
        trip_id,
        stop_id,
        arrival_delay_sec AS delay_10m_ago_sec
    FROM recent_base
    WHERE feed_timestamp_utc >= max_ts - INTERVAL '10 minutes'
    ORDER BY trip_id, stop_id, feed_timestamp_utc ASC
)
SELECT
    b.feed_timestamp_utc,
    b.trip_id,
    b.line_name,
    b.stop_id,
    b.stop_name,
    b.horizon_sec,
    b.arrival_delay_sec AS current_delay_sec,
    (b.arrival_delay_sec - COALESCE(d.delay_10m_ago_sec, b.arrival_delay_sec))
        AS delay_change_10m_sec,
    COALESCE(ls.line_mean_delay_15m, 0.0) AS line_mean_delay_15m,
    COALESCE(ls.line_max_delay_15m, 0.0) AS line_max_delay_15m,
    COALESCE(ls.active_trips_on_line, 1) AS active_trips_on_line,
    COALESCE(ss.stop_mean_delay_15m, ls.line_mean_delay_15m, 0.0)
        AS stop_mean_delay_15m
FROM recent_base b
LEFT JOIN line_stats ls ON b.line_name = ls.line_name
LEFT JOIN stop_stats ss ON b.stop_id = ss.stop_id
LEFT JOIN delay_10m_ago d
  ON b.trip_id = d.trip_id
 AND b.stop_id = d.stop_id
WHERE b.feed_timestamp_utc = b.max_ts
  AND b.horizon_sec BETWEEN 900 AND 1800
  AND (%s IS NULL OR b.line_name = %s)
ORDER BY b.arrival_delay_sec DESC
LIMIT %s;
"""


class DelayPredictionRequest(BaseModel):
    horizon_min: float = Field(..., ge=0.0, le=180.0)
    current_delay_sec: float
    delay_change_10m_sec: float = 0.0
    line_mean_delay_15m: float = 0.0
    line_max_delay_15m: float = 0.0
    active_trips_on_line: int = Field(1, ge=0)
    stop_mean_delay_15m: float = 0.0
    hour_sydney: int = Field(..., ge=0, le=23)
    minute_sydney: int = Field(..., ge=0, le=59)
    day_of_week: int = Field(..., ge=0, le=6)
    is_weekend: int = Field(..., ge=0, le=1)
    is_peak_hour: int = Field(..., ge=0, le=1)
    line_name: str = "T1"


class DelayPredictionResponse(BaseModel):
    model_name: str
    persistence_delay_sec: float
    predicted_delay_delta_sec: float
    predicted_delay_sec: float


class LivePredictionItem(BaseModel):
    trip_id: str
    line_name: str
    stop_id: str
    stop_name: str
    horizon_min: float
    persistence_delay_sec: float
    predicted_delay_delta_sec: float
    predicted_delay_sec: float


def get_model_path() -> Path:
    """Resolve model artifact path from environment or default location."""
    configured_path = os.getenv("MODEL_PATH")
    if configured_path:
        return Path(configured_path)
    return DEFAULT_MODEL_PATH


def load_model_artifact() -> dict[str, Any] | None:
    """Load the saved joblib model artifact if it exists on disk."""
    model_path = get_model_path()
    if not model_path.exists():
        return None
    return joblib.load(model_path)


def require_model_artifact() -> dict[str, Any]:
    """Return the loaded model artifact or raise HTTP 503."""
    artifact = model_state.get("artifact")
    if artifact is None:
        raise HTTPException(
            status_code=503,
            detail="Model artifact not loaded. Run src/models/train.py first.",
        )
    return artifact


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    model_state["artifact"] = load_model_artifact()
    yield
    model_state["artifact"] = None


app = FastAPI(
    title="Sydney Trains Delay Predictor API",
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health")
def health_check() -> dict[str, Any]:
    artifact = model_state.get("artifact")
    if artifact is None:
        return {
            "status": "degraded",
            "model_loaded": False,
            "model_name": None,
            "val_mae_sec": None,
        }

    return {
        "status": "ok",
        "model_loaded": True,
        "model_name": artifact["model_name"],
        "val_mae_sec": round(float(artifact["val_mae_sec"]), 2),
    }


@app.post("/predict", response_model=DelayPredictionResponse)
def predict_delay(payload: DelayPredictionRequest) -> DelayPredictionResponse:
    artifact = require_model_artifact()
    pipeline = artifact["pipeline"]

    feature_row = payload.model_dump()
    feature_df = pd.DataFrame([feature_row])[ALL_FEATURES]

    predicted_delta = float(pipeline.predict(feature_df)[0])
    predicted_delay = payload.current_delay_sec + predicted_delta

    return DelayPredictionResponse(
        model_name=artifact["model_name"],
        persistence_delay_sec=round(payload.current_delay_sec, 2),
        predicted_delay_delta_sec=round(predicted_delta, 2),
        predicted_delay_sec=round(predicted_delay, 2),
    )


@app.get("/predict/live", response_model=list[LivePredictionItem])
def predict_live_delays(
    line_name: Annotated[str | None, Query(description="Filter by line, e.g. T1")] = None,
    limit: Annotated[int, Query(ge=1, le=50)] = 10,
) -> list[LivePredictionItem]:
    artifact = require_model_artifact()
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise HTTPException(
            status_code=503,
            detail="DATABASE_URL is not configured.",
        )

    connection = psycopg2.connect(database_url)
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute(LIVE_FEATURES_QUERY, (line_name, line_name, limit))
            rows = cursor.fetchall()
    finally:
        connection.close()

    if not rows:
        return []

    feature_records: list[dict[str, Any]] = []
    metadata_records: list[dict[str, Any]] = []

    for row in rows:
        feed_ts = row[0]
        local_ts = feed_ts.astimezone(SYDNEY_TZ)
        day_idx = local_ts.weekday()
        hour = local_ts.hour

        if day_idx >= 5:
            is_weekend = 1
            is_peak_hour = 0
        else:
            is_weekend = 0
            in_morning_peak = 7 <= hour <= 9
            in_evening_peak = 16 <= hour <= 18
            if in_morning_peak or in_evening_peak:
                is_peak_hour = 1
            else:
                is_peak_hour = 0

        horizon_min = float(row[5]) / 60.0
        current_delay = float(row[6])

        feature_records.append(
            {
                "horizon_min": horizon_min,
                "current_delay_sec": current_delay,
                "delay_change_10m_sec": float(row[7]),
                "line_mean_delay_15m": float(row[8]),
                "line_max_delay_15m": float(row[9]),
                "active_trips_on_line": int(row[10]),
                "stop_mean_delay_15m": float(row[11]),
                "hour_sydney": hour,
                "minute_sydney": local_ts.minute,
                "day_of_week": day_idx,
                "is_weekend": is_weekend,
                "is_peak_hour": is_peak_hour,
                "line_name": str(row[2]),
            }
        )
        metadata_records.append(
            {
                "trip_id": str(row[1]),
                "line_name": str(row[2]),
                "stop_id": str(row[3]),
                "stop_name": str(row[4]),
                "horizon_min": horizon_min,
                "current_delay_sec": current_delay,
            }
        )

    feature_df = pd.DataFrame(feature_records)[ALL_FEATURES]
    predicted_deltas = artifact["pipeline"].predict(feature_df)

    predictions: list[LivePredictionItem] = []
    for meta, delta_val in zip(metadata_records, predicted_deltas, strict=True):
        delta_float = float(delta_val)
        predicted_delay = meta["current_delay_sec"] + delta_float
        predictions.append(
            LivePredictionItem(
                trip_id=meta["trip_id"],
                line_name=meta["line_name"],
                stop_id=meta["stop_id"],
                stop_name=meta["stop_name"],
                horizon_min=round(meta["horizon_min"], 2),
                persistence_delay_sec=round(meta["current_delay_sec"], 2),
                predicted_delay_delta_sec=round(delta_float, 2),
                predicted_delay_sec=round(predicted_delay, 2),
            )
        )

    return predictions