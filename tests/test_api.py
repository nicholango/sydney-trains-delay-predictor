from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

from src.api.app import app
from src.models.train import ALL_FEATURES, build_ridge_pipeline


def create_dummy_model_artifact(model_path: Path) -> None:
    """Fit and save a small Ridge pipeline for offline API tests."""
    sample_rows = [
        {
            "horizon_min": 20.0,
            "current_delay_sec": 120.0,
            "delay_change_10m_sec": 30.0,
            "line_mean_delay_15m": 90.0,
            "line_max_delay_15m": 240.0,
            "active_trips_on_line": 15,
            "stop_mean_delay_15m": 80.0,
            "hour_sydney": 17,
            "minute_sydney": 15,
            "day_of_week": 2,
            "is_weekend": 0,
            "is_peak_hour": 1,
            "line_name": "T1",
        },
        {
            "horizon_min": 15.0,
            "current_delay_sec": 0.0,
            "delay_change_10m_sec": 0.0,
            "line_mean_delay_15m": 10.0,
            "line_max_delay_15m": 60.0,
            "active_trips_on_line": 8,
            "stop_mean_delay_15m": 5.0,
            "hour_sydney": 11,
            "minute_sydney": 30,
            "day_of_week": 2,
            "is_weekend": 0,
            "is_peak_hour": 0,
            "line_name": "T4",
        },
    ]
    x_train = pd.DataFrame(sample_rows)[ALL_FEATURES]
    y_train = np.array([25.0, -5.0])

    pipeline = build_ridge_pipeline()
    pipeline.fit(x_train, y_train)

    artifact = {
        "model_name": "ridge_regression",
        "pipeline": pipeline,
        "feature_columns": ALL_FEATURES,
        "val_mae_sec": 15.0,
    }
    joblib.dump(artifact, model_path)


def test_health_and_predict_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model_path = tmp_path / "test_model.joblib"
    create_dummy_model_artifact(model_path)
    monkeypatch.setenv("MODEL_PATH", str(model_path))

    with TestClient(app) as client:
        health_response = client.get("/health")
        assert health_response.status_code == 200
        health_data = health_response.json()
        assert health_data["status"] == "ok"
        assert health_data["model_loaded"] is True
        assert health_data["model_name"] == "ridge_regression"

        payload = {
            "horizon_min": 18.0,
            "current_delay_sec": 100.0,
            "delay_change_10m_sec": 20.0,
            "line_mean_delay_15m": 85.0,
            "line_max_delay_15m": 200.0,
            "active_trips_on_line": 12,
            "stop_mean_delay_15m": 70.0,
            "hour_sydney": 17,
            "minute_sydney": 30,
            "day_of_week": 2,
            "is_weekend": 0,
            "is_peak_hour": 1,
            "line_name": "T1",
        }
        predict_response = client.post("/predict", json=payload)
        assert predict_response.status_code == 200
        body = predict_response.json()
        assert body["model_name"] == "ridge_regression"
        assert body["persistence_delay_sec"] == 100.0
        assert isinstance(body["predicted_delay_sec"], float)