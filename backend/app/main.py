from contextlib import asynccontextmanager
from datetime import date
import logging

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware

from backend.app.analytics import AnalyticsService
from backend.app.config import DATA_PATH, MODEL_ARTIFACT_PATH
from backend.app.model_store import ModelStore
from backend.app.schemas import PredictionRequest
from backend.app.serializers import json_value


LOGGER = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app):
    app.state.analytics = AnalyticsService(DATA_PATH)
    app.state.model_store = None
    if DATA_PATH.is_file() and MODEL_ARTIFACT_PATH.is_file():
        try:
            app.state.model_store = ModelStore.load(MODEL_ARTIFACT_PATH)
            LOGGER.info("Loaded model bundle from %s", MODEL_ARTIFACT_PATH)
        except Exception:
            LOGGER.exception("Unable to load model artifact: %s", MODEL_ARTIFACT_PATH)
            raise
    yield


app = FastAPI(
    title="CPCB 2026 Air Quality Analytics API",
    description="Analytics and PM2.5 regression backed by the 2026 CPCB Parquet dataset.",
    version="1.0.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:8501",
        "http://127.0.0.1:8501",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)


def analytics(request: Request):
    service = getattr(request.app.state, "analytics", None)
    if service is None:
        raise HTTPException(status_code=503, detail="Analytics service is not ready.")
    if not DATA_PATH.is_file():
        raise HTTPException(
            status_code=503,
            detail=f"2026 CPCB Parquet dataset is unavailable: {DATA_PATH}",
        )
    return service


def model_store(request: Request):
    store = getattr(request.app.state, "model_store", None)
    if store is None:
        raise HTTPException(
            status_code=503,
            detail=(
                "PM2.5 model bundle is unavailable. Run "
                "`python -m src.models.train_pm25_artifacts` first."
            ),
        )
    return store


@app.get("/api/health")
def health(request: Request):
    data_ready = DATA_PATH.is_file()
    model_ready = getattr(request.app.state, "model_store", None) is not None
    return {
        "status": "ok" if data_ready and model_ready else "degraded",
        "dataset_available": data_ready,
        "model_bundle_available": model_ready,
        "dataset_name": DATA_PATH.name,
    }


@app.get("/api/dashboard/summary")
def dashboard_summary(
    request: Request,
    state: str | None = None,
    city: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
):
    try:
        return analytics(request).summary(
            state=state,
            city=city,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        LOGGER.exception("Dashboard summary query failed")
        raise HTTPException(status_code=500, detail="Unable to query dashboard summary.") from exc


@app.get("/api/analytics/trends")
def analytics_trends(
    request: Request,
    pollutant: str = "PM2.5 (µg/m³)",
    granularity: str = Query(default="day", pattern="^(day|week|month)$"),
    state: str | None = None,
    city: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
):
    try:
        return {
            "pollutant": pollutant,
            "granularity": granularity,
            "data": analytics(request).trends(
                pollutant,
                granularity,
                state,
                city,
                start_date,
                end_date,
            ),
        }
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        LOGGER.exception("Trend query failed")
        raise HTTPException(status_code=500, detail="Unable to query pollution trends.") from exc


@app.get("/api/analytics/cities")
def analytics_cities(
    request: Request,
    state: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
    limit: int = Query(default=100, ge=1, le=2000),
):
    try:
        return {
            "data": analytics(request).cities(
                state=state,
                start_date=start_date,
                end_date=end_date,
                limit=limit,
            )
        }
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        LOGGER.exception("City analytics query failed")
        raise HTTPException(status_code=500, detail="Unable to query city analytics.") from exc


@app.get("/api/analytics/pollutants")
def analytics_pollutants(
    request: Request,
    state: str | None = None,
    city: str | None = None,
    start_date: date | None = None,
    end_date: date | None = None,
):
    try:
        return analytics(request).pollutants(
            state=state,
            city=city,
            start_date=start_date,
            end_date=end_date,
        )
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        LOGGER.exception("Pollutant analytics query failed")
        raise HTTPException(status_code=500, detail="Unable to query pollutant analytics.") from exc


@app.post("/api/predict")
def predict(request: Request, payload: PredictionRequest):
    store = model_store(request)
    try:
        return store.predict(payload.features, payload.timestamp)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except Exception as exc:
        LOGGER.exception("PM2.5 prediction failed")
        raise HTTPException(status_code=500, detail="PM2.5 prediction failed.") from exc


@app.get("/api/models/compare")
def model_comparison(request: Request):
    try:
        return json_value(model_store(request).comparison())
    except Exception as exc:
        if isinstance(exc, HTTPException):
            raise
        LOGGER.exception("Model comparison request failed")
        raise HTTPException(status_code=500, detail="Unable to load model comparison.") from exc
