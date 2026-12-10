import logging
from pathlib import Path

import joblib
import mlflow
import numpy as np
import pandas as pd
from lightgbm import LGBMRegressor
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

DEFAULT_FEATURES_PATH = Path("data/features.parquet")
DEFAULT_MODEL_PATH = Path("models/delay_model.joblib")
MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"
MLFLOW_EXPERIMENT_NAME = "sydney-trains-delay-predictor"

NUMERIC_FEATURES = [
    "horizon_min",
    "current_delay_sec",
    "delay_change_10m_sec",
    "line_mean_delay_15m",
    "line_max_delay_15m",
    "active_trips_on_line",
    "stop_mean_delay_15m",
    "hour_sydney",
    "minute_sydney",
    "day_of_week",
    "is_weekend",
    "is_peak_hour",
]
CATEGORICAL_FEATURES = ["line_name"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES


def chronological_split(
    df: pd.DataFrame,
    train_fraction: float = 0.8,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split observations chronologically so validation strictly follows training."""
    sorted_df = df.sort_values("feed_timestamp_utc").reset_index(drop=True)
    split_idx = int(len(sorted_df) * train_fraction)

    if split_idx < 10 or (len(sorted_df) - split_idx) < 5:
        raise ValueError(
            f"Not enough rows ({len(sorted_df)}) for chronological split. "
            "Collect more snapshots and re-run build_features.py first."
        )

    train_df = sorted_df.iloc[:split_idx].copy()
    val_df = sorted_df.iloc[split_idx:].copy()
    return train_df, val_df


def compute_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> dict[str, float]:
    """Compute MAE, RMSE, and percentage of predictions within 60 seconds."""
    abs_errors = np.abs(y_true - y_pred)
    within_60s_pct = float(np.mean(abs_errors <= 60.0) * 100.0)

    return {
        "mae_sec": float(mean_absolute_error(y_true, y_pred)),
        "rmse_sec": float(root_mean_squared_error(y_true, y_pred)),
        "within_60s_pct": within_60s_pct,
    }


def build_ridge_pipeline() -> Pipeline:
    """Create a Ridge regression pipeline for residual delay prediction."""
    numeric_transformer = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_transformer = OneHotEncoder(handle_unknown="ignore")

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", Ridge(alpha=10.0)),
        ]
    )


def build_lgbm_pipeline() -> Pipeline:
    """Create a LightGBM pipeline for residual delay prediction."""
    numeric_transformer = SimpleImputer(strategy="median")
    categorical_transformer = OneHotEncoder(
        handle_unknown="ignore",
        sparse_output=False,
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_transformer, NUMERIC_FEATURES),
            ("cat", categorical_transformer, CATEGORICAL_FEATURES),
        ]
    )

    regressor = LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=31,
        min_child_samples=10,
        random_state=42,
        verbosity=-1,
    )

    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("regressor", regressor),
        ]
    )


def log_run_to_mlflow(
    run_name: str,
    params: dict[str, object],
    metrics: dict[str, float],
) -> None:
    """Record parameters and evaluation metrics for a single experiment run."""
    with mlflow.start_run(run_name=run_name):
        mlflow.log_params(params)
        mlflow.log_metrics(metrics)


def train_and_evaluate(
    features_path: Path = DEFAULT_FEATURES_PATH,
    model_output_path: Path = DEFAULT_MODEL_PATH,
) -> dict[str, dict[str, float]]:
    """Train baselines and ML models, track runs in MLflow, and save the best model."""
    df = pd.read_parquet(features_path)
    train_df, val_df = chronological_split(df, train_fraction=0.8)

    y_val_true = val_df["target_delay_sec"].to_numpy(dtype=float)
    val_current_delay = val_df["current_delay_sec"].to_numpy(dtype=float)

    x_train = train_df[ALL_FEATURES]
    y_train_delta = train_df["delay_delta_target_sec"].to_numpy(dtype=float)
    x_val = val_df[ALL_FEATURES]

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(MLFLOW_EXPERIMENT_NAME)

    common_params: dict[str, object] = {
        "train_rows": len(train_df),
        "val_rows": len(val_df),
        "split_strategy": "chronological_80_20",
        "target_formulation": "residual_delay_delta",
    }

    results: dict[str, dict[str, float]] = {}

    # 1. Timetable baseline (predict 0 delay)
    timetable_preds = np.zeros_like(y_val_true)
    results["timetable_baseline"] = compute_metrics(y_val_true, timetable_preds)
    log_run_to_mlflow(
        run_name="timetable_baseline",
        params={**common_params, "model_type": "timetable_zero"},
        metrics=results["timetable_baseline"],
    )

    # 2. Persistence baseline (predict TfNSW's current projected delay)
    persistence_preds = val_current_delay.copy()
    results["persistence_baseline"] = compute_metrics(y_val_true, persistence_preds)
    log_run_to_mlflow(
        run_name="persistence_baseline",
        params={**common_params, "model_type": "persistence"},
        metrics=results["persistence_baseline"],
    )

    # 3. Ridge regression and LightGBM
    candidate_models = {
        "ridge_regression": build_ridge_pipeline(),
        "lightgbm": build_lgbm_pipeline(),
    }

    best_model_name = ""
    best_model_mae = float("inf")
    best_pipeline: Pipeline | None = None

    for model_name, pipeline in candidate_models.items():
        pipeline.fit(x_train, y_train_delta)
        predicted_delta = pipeline.predict(x_val)
        predicted_delay = val_current_delay + predicted_delta

        metrics = compute_metrics(y_val_true, predicted_delay)
        results[model_name] = metrics

        log_run_to_mlflow(
            run_name=model_name,
            params={**common_params, "model_type": model_name},
            metrics=metrics,
        )

        if metrics["mae_sec"] < best_model_mae:
            best_model_mae = metrics["mae_sec"]
            best_model_name = model_name
            best_pipeline = pipeline

    if best_pipeline is not None:
        model_output_path.parent.mkdir(parents=True, exist_ok=True)
        artifact = {
            "model_name": best_model_name,
            "pipeline": best_pipeline,
            "feature_columns": ALL_FEATURES,
            "val_mae_sec": best_model_mae,
        }
        joblib.dump(artifact, model_output_path)
        logger.info(
            "Saved best ML model (%s, val MAE=%.2f sec) to %s",
            best_model_name,
            best_model_mae,
            model_output_path,
        )

    for name, metrics in results.items():
        logger.info(
            "%-22s | MAE: %6.2f sec | RMSE: %6.2f sec | Within 60s: %5.1f%%",
            name,
            metrics["mae_sec"],
            metrics["rmse_sec"],
            metrics["within_60s_pct"],
        )

    return results


def main() -> None:
    train_and_evaluate()


if __name__ == "__main__":
    main()