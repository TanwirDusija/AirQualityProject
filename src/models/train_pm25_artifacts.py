import argparse
import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.inspection import permutation_importance
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GroupShuffleSplit

from src.models.pm25_prediction import (
    PM25,
    NONNEGATIVE_MEASUREMENTS,
    build_pm25_models,
    clean_pm25_data,
    cross_validate_pm25_models,
    load_pm25_data,
    prepare_pm25_features,
    tune_pm25_models,
)


LOGGER = logging.getLogger(__name__)
ARTIFACT_DIR_NAME = "artifacts"
ARTIFACT_NAME = "pm25_models.joblib"
TEMPORAL_FEATURES = {"hour_sin", "hour_cos", "dayofweek", "month"}

UNITS = {
    "PM10 (µg/m³)": "µg/m³",
    "NO (µg/m³)": "µg/m³",
    "NO2 (µg/m³)": "µg/m³",
    "NOx (ppb)": "ppb",
    "NH3 (µg/m³)": "µg/m³",
    "SO2 (µg/m³)": "µg/m³",
    "CO (mg/m³)": "mg/m³",
    "Ozone (µg/m³)": "µg/m³",
    "Benzene (µg/m³)": "µg/m³",
    "Toluene (µg/m³)": "µg/m³",
    "Xylene (µg/m³)": "µg/m³",
    "O Xylene (µg/m³)": "µg/m³",
    "Eth-Benzene (µg/m³)": "µg/m³",
    "MP-Xylene (µg/m³)": "µg/m³",
    "AT (°C)": "°C",
    "RH (%)": "%",
    "WS (m/s)": "m/s",
    "WD (deg)": "degrees",
    "RF (mm)": "mm",
    "TOT-RF (mm)": "mm",
    "SR (W/mt2)": "W/m²",
    "BP (mmHg)": "mmHg",
    "VWS (m/s)": "m/s",
}


def build_input_schema(feature_names, defaults):
    schema = []
    for name in feature_names:
        category = (
            "Pollutants"
            if name in UNITS and name not in {"AT (°C)", "RH (%)", "WS (m/s)", "WD (deg)"}
            else "Weather and environment"
        )
        schema.append(
            {
                "name": name,
                "unit": UNITS.get(name, "value"),
                "category": category,
                "default": float(defaults[name]),
                "minimum": (
                    0.0
                    if name in NONNEGATIVE_MEASUREMENTS
                    else 0.0
                    if name == "RH (%)"
                    else 0.0
                    if name == "WD (deg)"
                    else None
                ),
                "maximum": (
                    100.0 if name == "RH (%)"
                    else 360.0 if name == "WD (deg)"
                    else None
                ),
            }
        )
    return schema


def train_and_save(sample_size=50_000, random_state=42, test_size=0.2):
    frame, project_root = load_pm25_data(
        sample_size=sample_size,
        random_state=random_state,
    )
    frame, quality_report = clean_pm25_data(frame)
    X, y, _, feature_names = prepare_pm25_features(frame)
    groups = frame.loc[X.index, "Station ID"].fillna("Unknown").astype(str)

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=random_state,
    )
    train_idx, test_idx = next(splitter.split(X, y, groups))
    X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
    y_train, y_test = y.iloc[train_idx], y.iloc[test_idx]
    train_groups = groups.iloc[train_idx]

    if train_groups.nunique() < 3:
        raise ValueError("At least three stations are required for grouped CV.")

    base_models = build_pm25_models(random_state)
    tuned_models, tuning_report = tune_pm25_models(
        base_models,
        X_train,
        y_train,
        cv_splits=3,
        random_state=random_state,
        groups=train_groups,
    )
    cv_scores = cross_validate_pm25_models(
        tuned_models,
        X_train,
        y_train,
        cv_splits=3,
        random_state=random_state,
        groups=train_groups,
    )

    cv_rank = cv_scores.set_index("Model")["CV_RMSE_mean"]
    model_rows = []
    prediction_rows = []
    for name, model in tuned_models.items():
        train_prediction = model.predict(X_train)
        test_prediction = model.predict(X_test)
        model_rows.append(
            {
                "Model": name,
                "MAE": mean_absolute_error(y_test, test_prediction),
                "MSE": mean_squared_error(y_test, test_prediction),
                "RMSE": mean_squared_error(y_test, test_prediction) ** 0.5,
                "R2": r2_score(y_test, test_prediction),
                "Train_RMSE": mean_squared_error(y_train, train_prediction) ** 0.5,
                "Train_R2": r2_score(y_train, train_prediction),
                "CV_RMSE_mean": float(cv_rank[name]),
                "CV_RMSE_std": float(
                    cv_scores.set_index("Model").loc[name, "CV_RMSE_std"]
                ),
                "CV_R2_mean": float(
                    cv_scores.set_index("Model").loc[name, "CV_R2_mean"]
                ),
            }
        )
        prediction_rows.extend(
            {
                "Model": name,
                "Actual_PM25": float(actual),
                "Predicted_PM25": float(predicted),
                "Residual": float(actual - predicted),
            }
            for actual, predicted in zip(y_test, test_prediction)
        )

    comparison = pd.DataFrame(model_rows).sort_values("CV_RMSE_mean")
    training_times = tuning_report.set_index("Model")["Training_Time_Seconds"]
    comparison.insert(
        1,
        "Training_Time_Seconds",
        comparison["Model"].map(training_times),
    )
    predictions = pd.DataFrame(prediction_rows)
    best_model_name = str(comparison.iloc[0]["Model"])
    best_pipeline = tuned_models[best_model_name]

    importance_size = min(1500, len(X_test))
    importance_idx = np.random.default_rng(random_state).choice(
        len(X_test), size=importance_size, replace=False
    )
    importance = permutation_importance(
        best_pipeline,
        X_test.iloc[importance_idx],
        y_test.iloc[importance_idx],
        scoring="neg_root_mean_squared_error",
        n_repeats=3,
        random_state=random_state,
        n_jobs=1,
    )
    feature_importance = pd.DataFrame(
        {
            "Feature": feature_names,
            "Importance_Mean": importance.importances_mean,
            "Importance_Std": importance.importances_std,
        }
    ).sort_values("Importance_Mean", ascending=False)

    defaults = X_train.median().replace([np.inf, -np.inf], np.nan).fillna(0)
    input_features = [name for name in feature_names if name not in TEMPORAL_FEATURES]
    missing_input = set(input_features) - set(defaults.index)
    if missing_input:
        raise ValueError(f"No training defaults for model inputs: {missing_input}")

    artifact_dir = project_root / ARTIFACT_DIR_NAME
    artifact_dir.mkdir(parents=True, exist_ok=True)
    artifact_path = artifact_dir / ARTIFACT_NAME

    artifact = {
        "version": 1,
        "source_dataset": "data/raw/cpcb-air-quality-2026.parquet",
        "target": PM25,
        "models": tuned_models,
        "model_names": list(tuned_models),
        "best_model": best_model_name,
        "feature_names": feature_names,
        "input_features": input_features,
        "input_schema": build_input_schema(input_features, defaults),
        "feature_defaults": {name: float(defaults[name]) for name in input_features},
        "temporal_features": sorted(TEMPORAL_FEATURES.intersection(feature_names)),
        "nonnegative_features": [
            name for name in input_features if name in NONNEGATIVE_MEASUREMENTS
        ],
        "comparison": comparison,
        "predictions": predictions,
        "feature_importance": feature_importance,
        "quality_report": quality_report,
        "sample_size": len(frame),
        "train_rows": len(X_train),
        "test_rows": len(X_test),
        "train_stations": int(train_groups.nunique()),
        "test_stations": int(groups.iloc[test_idx].nunique()),
        "random_state": random_state,
        "default_timestamp": pd.Timestamp(frame["Timestamp"].max()).isoformat(),
        "trained_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }

    joblib.dump(artifact, artifact_path, compress=3)
    comparison.to_csv(artifact_dir / "model_comparison.csv", index=False)
    cv_scores.to_csv(artifact_dir / "cross_validation.csv", index=False)
    tuning_report.to_csv(artifact_dir / "hyperparameter_tuning.csv", index=False)
    feature_importance.to_csv(artifact_dir / "feature_importance.csv", index=False)
    quality_report.to_csv(artifact_dir / "data_quality_report.csv", index=False)
    predictions.to_parquet(artifact_dir / "test_predictions.parquet", index=False)
    (artifact_dir / "model_metadata.json").write_text(
        json.dumps(
            {
                "source_dataset": artifact["source_dataset"],
                "target": PM25,
                "sample_size": artifact["sample_size"],
                "train_rows": artifact["train_rows"],
                "test_rows": artifact["test_rows"],
                "train_stations": artifact["train_stations"],
                "test_stations": artifact["test_stations"],
                "best_model": best_model_name,
                "feature_names": feature_names,
                "input_schema": artifact["input_schema"],
                "default_timestamp": artifact["default_timestamp"],
                "trained_at": artifact["trained_at"],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    LOGGER.info("Saved PM2.5 model bundle: %s", artifact_path)
    return artifact_path, comparison


def main():
    parser = argparse.ArgumentParser(
        description="Train and save the CPCB 2026 PM2.5 model bundle."
    )
    parser.add_argument("--sample-size", type=int, default=50_000)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument("--test-size", type=float, default=0.2)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    artifact_path, comparison = train_and_save(
        sample_size=args.sample_size,
        random_state=args.random_state,
        test_size=args.test_size,
    )
    print(f"Saved artifacts: {artifact_path}")
    print(comparison.to_string(index=False))


if __name__ == "__main__":
    main()
