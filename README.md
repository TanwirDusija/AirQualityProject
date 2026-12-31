# AirScope India

Streamlit and FastAPI platform for exploring CPCB 2026 air-quality observations
and comparing PM2.5 regression predictions. The source Parquet remains on the
backend; analytics use DuckDB and the frontend communicates with JSON HTTP
requests.

## Verified dataset

The application reads only:

```text
data/raw/cpcb-air-quality-2026.parquet
```

Its 29-column schema includes `State`, `City`, `Station ID`, `Timestamp`,
PM2.5/PM10 and other pollutant readings, and weather measurements. It contains
no latitude/longitude columns, so the app does not fabricate a map.

The combined dataset used by offline analysis is kept separately under
`data/processed/`.

## Setup

From the project root, activate the project virtual environment and install
application dependencies:

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-app.txt
```

Train and save the model pipelines once. The default uses a reproducible
50,000-row sample from the 2026 Parquet and holds out entire stations for
testing and grouped cross-validation:

```powershell
python -m src.models.train_pm25_artifacts
```

The generated bundle and evaluation outputs are saved under `artifacts/`.
The bundle includes each fitted model pipeline, its feature order/defaults,
station-held-out predictions, comparison metrics, and feature importance.
Models are loaded once at FastAPI startup; prediction requests do not train.

## Run locally

Start the backend in one terminal:

```powershell
python -m uvicorn backend.app.main:app --reload
```

Start the Streamlit frontend in a second terminal:

```powershell
python -m streamlit run frontend/app.py
```

Open the Streamlit URL printed by the command (normally
`http://localhost:8501`). FastAPI interactive documentation is at
`http://127.0.0.1:8000/docs`.

Optional environment settings:

```powershell
$env:AIR_QUALITY_DATA = "T:\AirQualityProject\data\raw\cpcb-air-quality-2026.parquet"
$env:AIR_QUALITY_MODEL_ARTIFACT = "T:\AirQualityProject\artifacts\pm25_models.joblib"
$env:AIR_QUALITY_API_URL = "http://127.0.0.1:8000"
```

## Application pages

- **Dashboard:** observation/station/city totals, PM2.5 summary cards, pollutant
  trends, state/city comparisons, and state/city/date filters.
- **Exploratory analysis:** measurement distributions and percentiles,
  missingness, correlation with PM2.5, IQR-based outlier review counts, and
  city/time views. Outliers are surfaced for review, not deleted.
- **PM2.5 prediction:** enter measurement values and timestamp; compare Linear
  Regression, Decision Tree, and XGBoost outputs from the same saved pipelines.
- **Model comparison:** station-held-out test and grouped CV metrics, training
  versus test performance, actual-vs-predicted and residual plots, and
  permutation feature importance.

These are same-time PM2.5 estimates from available sensor inputs, not future
forecasts. The app excludes PM2.5 itself and AQI-named fields from the model
inputs. State, city, and station identity are not predictor inputs; station
groups are held out during evaluation.

## API routes

- `GET /api/health`
- `GET /api/dashboard/summary`
- `GET /api/analytics/trends`
- `GET /api/analytics/cities`
- `GET /api/analytics/pollutants`
- `POST /api/predict`
- `GET /api/models/compare`

Analytics routes accept optional state, city, and date filters where
applicable. Prediction input fields are generated from the trained artifact and
validated against its exact model feature schema.

## Tests

Install the optional API test-client dependency and run the endpoint tests:

```powershell
python -m pip install -r requirements-test.txt
python -m unittest discover -s tests -v
```
