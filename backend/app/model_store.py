from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd


class ModelStore:
    def __init__(self, artifact):
        self.artifact = artifact
        self.models = artifact["models"]
        self.feature_names = list(artifact["feature_names"])
        self.input_features = list(artifact["input_features"])
        self.input_schema = artifact["input_schema"]

    @classmethod
    def load(cls, artifact_path):
        artifact_path = Path(artifact_path)
        if not artifact_path.is_file():
            raise FileNotFoundError(
                f"Model artifact does not exist: {artifact_path}. "
                "Train it with `python -m src.models.train_pm25_artifacts`."
            )
        return cls(joblib.load(artifact_path))

    def predict(self, features, timestamp):
        expected = set(self.input_features)
        supplied = set(features)
        missing = sorted(expected - supplied)
        extra = sorted(supplied - expected)
        if missing or extra:
            details = []
            if missing:
                details.append(f"missing features: {', '.join(missing)}")
            if extra:
                details.append(f"unknown features: {', '.join(extra)}")
            raise ValueError("; ".join(details))

        values = {name: float(features[name]) for name in self.input_features}
        constraints = {
            entry["name"]: entry
            for entry in self.input_schema
        }
        for name, value in values.items():
            if not np.isfinite(value):
                raise ValueError(f"{name} must be finite")
            bounds = constraints[name]
            if bounds.get("minimum") is not None and value < bounds["minimum"]:
                raise ValueError(
                    f"{name} must be at least {bounds['minimum']} {bounds['unit']}"
                )
            if bounds.get("maximum") is not None and value > bounds["maximum"]:
                raise ValueError(
                    f"{name} must be at most {bounds['maximum']} {bounds['unit']}"
                )

        timestamp = timestamp.replace(tzinfo=timezone.utc) if timestamp.tzinfo is None else timestamp
        timestamp = timestamp.astimezone(timezone.utc)
        row = dict(values)
        row["hour_sin"] = np.sin(2 * np.pi * timestamp.hour / 24)
        row["hour_cos"] = np.cos(2 * np.pi * timestamp.hour / 24)
        row["dayofweek"] = timestamp.weekday()
        row["month"] = timestamp.month

        matrix = pd.DataFrame(
            [{name: row[name] for name in self.feature_names}],
            columns=self.feature_names,
        )
        return {
            "target": self.artifact["target"],
            "unit": "µg/m³",
            "timestamp": timestamp.isoformat(),
            "predictions": {
                name: float(model.predict(matrix)[0])
                for name, model in self.models.items()
            },
            "recommended_model": self.artifact["best_model"],
        }

    def comparison(self, limit=1200):
        comparison = self.artifact["comparison"].replace(
            {np.nan: None}
        ).to_dict(orient="records")
        predictions = self.artifact["predictions"]
        if len(predictions) > limit:
            predictions = predictions.iloc[
                np.linspace(0, len(predictions) - 1, limit, dtype=int)
            ]
        return {
            "best_model": self.artifact["best_model"],
            "target": self.artifact["target"],
            "source_dataset": self.artifact["source_dataset"],
            "sample_size": self.artifact["sample_size"],
            "train_rows": self.artifact["train_rows"],
            "test_rows": self.artifact["test_rows"],
            "train_stations": self.artifact["train_stations"],
            "test_stations": self.artifact["test_stations"],
            "trained_at": self.artifact["trained_at"],
            "default_timestamp": self.artifact["default_timestamp"],
            "input_schema": self.input_schema,
            "comparison": comparison,
            "predictions": predictions.to_dict(orient="records"),
            "feature_importance": self.artifact["feature_importance"]
            .head(25)
            .to_dict(orient="records"),
        }
