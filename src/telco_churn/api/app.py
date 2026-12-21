"""FastAPI serving application: /health, /ready, /predict, /predict/batch (no /train)."""

from __future__ import annotations

import io
import os
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.responses import StreamingResponse
from pydantic import ValidationError

from configs.settings import ParamsConfig, load_env, load_params
from telco_churn import __version__ as APP_VERSION
from telco_churn.api.logging import configure_logging, get_logger, log_prediction_event
from telco_churn.api.predictor import ModelPredictor
from telco_churn.contracts.features import ALL_FEATURES, CustomerFeatures
from telco_churn.contracts.prediction import (
    HealthResponse,
    PredictionResponse,
    ReadyResponse,
    RiskBand,
)


def create_app(
    params: ParamsConfig | None = None,
    predictor: ModelPredictor | None = None,
) -> FastAPI:
    """Create FastAPI app with lifespan model loading and strict fail-closed readiness."""
    cfg = params or load_params()
    state_predictor = predictor or ModelPredictor()

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        # Load the exact pinned MODEL_VERSION once at startup (unless injected by tests)
        configure_logging()
        if not state_predictor.is_ready and state_predictor.load_error is None:
            state_predictor.load_pinned_model(cfg, load_env())
        logger = get_logger()
        if state_predictor.is_ready:
            logger.info(
                "model_loaded",
                model_version=state_predictor.model_version,
                threshold=state_predictor.threshold,
            )
        else:
            logger.error("model_load_failed", detail=state_predictor.load_error)
        yield

    app = FastAPI(
        title="Telco Churn MLOps API",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.params = cfg
    app.state.predictor = state_predictor

    def _require_ready() -> ModelPredictor:
        """Fail closed with HTTP 503 whenever the pinned model artifact is unavailable."""
        pred: ModelPredictor = app.state.predictor
        if not pred.is_ready:
            raise HTTPException(
                status_code=503,
                detail=pred.load_error or "Pinned model is not loaded.",
            )
        return pred

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        # Liveness probe: process is running (does not guarantee a loaded model)
        return HealthResponse(status="ok")

    @app.get("/ready", response_model=ReadyResponse)
    def ready() -> ReadyResponse:
        # Readiness probe: used by Docker/Render to verify model + version lineage
        pred = _require_ready()
        assert pred.model_version is not None and pred.threshold is not None
        return ReadyResponse(
            status="ready",
            model_version=pred.model_version,
            threshold=pred.threshold,
            app_version=APP_VERSION,
            git_sha=os.getenv("GIT_SHA", "local"),
        )

    @app.post("/predict", response_model=PredictionResponse)
    def predict(payload: CustomerFeatures) -> PredictionResponse:
        pred = _require_ready()
        assert pred.model_version is not None and pred.threshold is not None
        start = time.perf_counter()
        request_id = str(uuid.uuid4())

        prob, churn_flag, band, drivers = pred.predict_one(payload, cfg.evaluation.risk_bands)
        latency_ms = (time.perf_counter() - start) * 1000.0
        log_prediction_event(
            request_id=request_id,
            model_version=pred.model_version,
            churn_probability=prob,
            risk_band=band,
            latency_ms=latency_ms,
        )
        risk_band: RiskBand = band  # type: ignore[assignment]
        return PredictionResponse(
            churn_probability=prob,
            predicted_churn=churn_flag,
            risk_band=risk_band,
            model_version=pred.model_version,
            threshold=pred.threshold,
            top_drivers=drivers,
            request_id=request_id,
            timestamp_utc=datetime.now(UTC).isoformat(),
        )

    @app.post("/predict/batch")
    def predict_batch(file: Annotated[UploadFile, File()]) -> StreamingResponse:
        pred = _require_ready()
        assert pred.model_version is not None
        start = time.perf_counter()
        request_id = str(uuid.uuid4())

        # Read at most max_bytes + 1 so oversized uploads fail fast without exhausting RAM
        max_bytes = cfg.serving.max_upload_mb * 1024 * 1024
        raw_bytes = file.file.read(max_bytes + 1)
        if len(raw_bytes) > max_bytes:
            raise HTTPException(
                status_code=422,
                detail=f"Upload exceeds limit of {cfg.serving.max_upload_mb} MB.",
            )

        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise HTTPException(status_code=422, detail=f"Invalid CSV file: {exc}") from exc

        if df.empty:
            raise HTTPException(status_code=422, detail="Uploaded CSV contains 0 rows.")
        if len(df) > cfg.serving.max_batch_rows:
            raise HTTPException(
                status_code=422,
                detail=f"Batch exceeds max_batch_rows ({cfg.serving.max_batch_rows}).",
            )

        missing = [col for col in ALL_FEATURES if col not in df.columns]
        if missing:
            raise HTTPException(
                status_code=422,
                detail=f"CSV missing required feature columns: {missing}",
            )

        # Validate every row against the shared 9-feature Pydantic contract before scoring
        try:
            for record in df[list(ALL_FEATURES)].to_dict(orient="records"):
                CustomerFeatures.model_validate(record)
        except ValidationError as exc:
            raise HTTPException(status_code=422, detail=exc.errors()) from exc

        scored = pred.predict_batch(df, cfg.evaluation.risk_bands)
        latency_ms = (time.perf_counter() - start) * 1000.0
        log_prediction_event(
            request_id=request_id,
            model_version=pred.model_version,
            latency_ms=latency_ms,
            batch_size=len(scored),
        )

        # Stream scored CSV back as a downloadable attachment with correlation ID header
        buf = io.StringIO()
        scored.to_csv(buf, index=False)
        buf.seek(0)
        headers = {
            "Content-Disposition": 'attachment; filename="telco_churn_scored.csv"',
            "X-Request-ID": request_id,
        }
        return StreamingResponse(buf, media_type="text/csv", headers=headers)

    return app


app = create_app()
