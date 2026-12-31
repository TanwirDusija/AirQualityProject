import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import pandas as pd
from fastapi.testclient import TestClient

from backend.app import main
from backend.app.config import ANALYTIC_COLUMNS
from backend.app.model_store import ModelStore


class ConstantModel:
    def predict(self, frame):
        return [42.0] * len(frame)


class BackendAPITest(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.data_path = Path(self.temp_dir.name) / "fixture.parquet"
        fixture = pd.DataFrame(
            {
                "Station ID": ["s1", "s1", "s2", "s2"],
                "State": ["Delhi", "Delhi", "Maharashtra", "Maharashtra"],
                "City": ["Delhi", "Delhi", "Mumbai", "Mumbai"],
                "Station Name": ["station one", "station one", "station two", "station two"],
                "Timestamp": pd.to_datetime(
                    [
                        "2026-01-01T00:00:00Z",
                        "2026-01-01T01:00:00Z",
                        "2026-01-02T00:00:00Z",
                        "2026-01-02T01:00:00Z",
                    ],
                    utc=True,
                ),
            }
        )
        for index, column in enumerate(ANALYTIC_COLUMNS):
            fixture[column] = [
                float(index + 1),
                float(index + 2),
                float(index + 3),
                None,
            ]
        fixture["PM2.5 (µg/m³)"] = [10.0, 20.0, 30.0, None]
        fixture.to_parquet(self.data_path, index=False)
        patcher = patch.multiple(
            main,
            DATA_PATH=self.data_path,
            MODEL_ARTIFACT_PATH=Path(self.temp_dir.name) / "missing.joblib",
        )
        patcher.start()
        self.addCleanup(patcher.stop)
        self.client_context = TestClient(main.app)
        self.client = self.client_context.__enter__()
        self.addCleanup(self.client_context.__exit__, None, None, None)

    def test_health_and_analytics_routes(self):
        health = self.client.get("/api/health")
        self.assertEqual(health.status_code, 200)
        self.assertTrue(health.json()["dataset_available"])
        self.assertFalse(health.json()["model_bundle_available"])

        summary = self.client.get("/api/dashboard/summary")
        self.assertEqual(summary.status_code, 200)
        self.assertEqual(summary.json()["observation_count"], 4)
        self.assertEqual(summary.json()["station_count"], 2)

        trends = self.client.get(
            "/api/analytics/trends",
            params={"pollutant": "PM2.5 (µg/m³)", "granularity": "day"},
        )
        self.assertEqual(trends.status_code, 200)
        self.assertEqual(len(trends.json()["data"]), 2)

        cities = self.client.get("/api/analytics/cities", params={"limit": 10})
        self.assertEqual(cities.status_code, 200)
        self.assertEqual(len(cities.json()["data"]), 2)

        pollutants = self.client.get("/api/analytics/pollutants")
        self.assertEqual(pollutants.status_code, 200)
        self.assertEqual(len(pollutants.json()["metrics"]), len(ANALYTIC_COLUMNS))
        self.assertIn("PM10 (µg/m³)", pollutants.json()["pm25_correlations"])

        filtered = self.client.get(
            "/api/analytics/pollutants",
            params={"start_date": "2026-01-01", "end_date": "2026-01-01"},
        )
        self.assertEqual(filtered.status_code, 200)
        pm25 = next(
            row
            for row in filtered.json()["metrics"]
            if row["pollutant"] == "PM2.5 (µg/m³)"
        )
        self.assertEqual(pm25["observations"], 2)

    def test_prediction_validation_and_model_comparison(self):
        artifact = {
            "target": "PM2.5 (µg/m³)",
            "models": {"Linear Regression": ConstantModel()},
            "model_names": ["Linear Regression"],
            "best_model": "Linear Regression",
            "feature_names": ["PM10 (µg/m³)", "hour_sin", "hour_cos", "dayofweek", "month"],
            "input_features": ["PM10 (µg/m³)"],
            "input_schema": [
                {
                    "name": "PM10 (µg/m³)",
                    "unit": "µg/m³",
                    "minimum": 0.0,
                    "maximum": None,
                    "category": "Pollutants",
                    "default": 20.0,
                }
            ],
            "source_dataset": "data/raw/cpcb-air-quality-2026.parquet",
            "sample_size": 4,
            "train_rows": 2,
            "test_rows": 2,
            "train_stations": 1,
            "test_stations": 1,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "default_timestamp": "2026-01-01T12:00:00",
            "comparison": pd.DataFrame([{"Model": "Linear Regression", "RMSE": 1.0}]),
            "predictions": pd.DataFrame(
                [
                    {
                        "Model": "Linear Regression",
                        "Actual_PM25": 20.0,
                        "Predicted_PM25": 21.0,
                        "Residual": -1.0,
                    }
                ]
            ),
            "feature_importance": pd.DataFrame(
                [{"Feature": "PM10 (µg/m³)", "Importance_Mean": 1.0, "Importance_Std": 0.1}]
            ),
        }
        self.client.app.state.model_store = ModelStore(artifact)
        prediction = self.client.post(
            "/api/predict",
            json={
                "timestamp": "2026-01-01T01:00:00Z",
                "features": {"PM10 (µg/m³)": 30.0},
            },
        )
        self.assertEqual(prediction.status_code, 200)
        self.assertEqual(
            prediction.json()["predictions"]["Linear Regression"],
            42.0,
        )

        invalid = self.client.post(
            "/api/predict",
            json={
                "timestamp": "2026-01-01T01:00:00Z",
                "features": {"PM10 (µg/m³)": -1.0},
            },
        )
        self.assertEqual(invalid.status_code, 422)

        comparison = self.client.get("/api/models/compare")
        self.assertEqual(comparison.status_code, 200)
        self.assertEqual(comparison.json()["best_model"], "Linear Regression")
        self.assertEqual(comparison.json()["default_timestamp"], "2026-01-01T12:00:00")

    def test_unsupported_pollutant_rejected(self):
        response = self.client.get(
            "/api/analytics/trends",
            params={"pollutant": "not-a-column"},
        )
        self.assertEqual(response.status_code, 422)

    def test_invalid_date_rejected(self):
        response = self.client.get(
            "/api/dashboard/summary",
            params={"start_date": "not-a-date"},
        )
        self.assertEqual(response.status_code, 422)

    def tearDown(self):
        self.temp_dir.cleanup()


if __name__ == "__main__":
    unittest.main()
