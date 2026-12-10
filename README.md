# Sydney Trains Real-Time Delay Predictor

End-to-end machine learning pipeline that ingests live Transport for NSW (TfNSW) GTFS-Realtime Protobuf feeds into PostgreSQL, engineers leakage-free rolling network congestion features, tracks experiments in MLflow, and serves 15–30 minute arrival delay forecasts via FastAPI.

## Problem Formulation

TfNSW's live TripUpdates feed projects a train's current observed delay forward onto all downstream stops (a persistence forecast). This pipeline evaluates whether recent delay momentum and network-wide congestion can improve on that projection:

* **Prediction Horizon:** Observations made 15–30 minutes before scheduled/predicted arrival (`horizon_sec` between `900` and `1800`).
* **Target (`delay_delta_target_sec`):** Residual change between the current TfNSW projected delay and the realized arrival delay observed when the train reaches the stop.
* **Leakage Prevention:** Rolling 15-minute line/stop congestion and 10-minute trip momentum are computed strictly backward-looking in PostgreSQL (`RANGE BETWEEN INTERVAL ... PRECEDING AND CURRENT ROW`), and models are evaluated on a strict chronological 80/20 split.

## Architecture

```text
TfNSW GTFS-RT (Protobuf) + Static GTFS
        │
        ▼
  Ingestion Worker (src/ingest/)
        │  idempotent batch upserts
        ▼
  PostgreSQL 16 (Docker)
        │  rolling SQL window features
        ▼
  Feature Pipeline (src/features/build_features.py) ──► data/features.parquet
        │
        ▼
  Training & Evaluation (src/models/train.py) ──► MLflow (SQLite) + models/delay_model.joblib
        │
        ▼
  FastAPI Service (src/api/app.py) ──► GET /health, POST /predict, GET /predict/live
```

## Baseline & Model Results (Initial Evening-Peak Slice)

*Chronological 80/20 holdout evaluation (1,156 labelled observations across 24 trips; updated as multi-day peak/off-peak snapshots accumulate):*

| Model | MAE (sec) | RMSE (sec) | Within 60s (%) |
| :--- | :---: | :---: | :---: |
| Timetable Baseline (0 delay) | 136.07 | 277.01 | 68.1% |
| Persistence Baseline (TfNSW live) | 42.65 | 74.64 | 73.7% |
| Ridge Regression (residual) | 49.05 | 86.05 | 76.7% |
| LightGBM (residual) | 55.03 | 86.05 | 72.0% |

## Quickstart

### 1. Configure Environment
```bash
cp .env.example .env
# Add your TfNSW Open Data Hub API key to .env
```

### 2. Start PostgreSQL & Load Static GTFS
```bash
docker compose up -d
python3.12 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
python src/ingest/load_static_gtfs.py
```

### 3. Collect Live Snapshots, Build Features & Train
```bash
# Terminal 1: Poll live TripUpdates every 120s
python src/ingest/fetch_trip_updates.py

# Terminal 2: Build features and train/log models to MLflow
python src/features/build_features.py
python src/models/train.py
```

### 4. Serve Predictions (Local or Docker)
```bash
# Local
uvicorn src.api.app:app --reload

# Or via Docker Compose
docker compose up --build -d api
```

Open `http://127.0.0.1:8000/docs` to query `/health`, `/predict`, and `/predict/live`.

## Testing & CI
```bash
ruff check src tests
pytest -v
```
GitHub Actions automatically runs `ruff` and `pytest` on every push and pull request to `main`.