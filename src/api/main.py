"""AlphaFlow FastAPI serving application for all Financial Intelligence models.

Run locally from repository root:
    uvicorn src.api.main:app --host 0.0.0.0 --port 8000 --reload
"""

from __future__ import annotations

import io
import logging
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.responses import JSONResponse

from src.api.logging_config import configure_logging
from src.api.model_store import SERVED_TASKS, ModelNotLoadedError, ModelStore
from src.api.schemas import (
    AssociationRulesResponse,
    BalanceRequest,
    BalanceResponse,
    BatchChurnItem,
    BatchChurnResponse,
    ChurnRequest,
    ChurnResponse,
    HealthResponse,
    KseForecastResponse,
    ModelStatus,
    RecommendationResponse,
    SegmentRequest,
    SegmentResponse,
    SimilarItemsResponse,
)
from src.config import get_settings
from src.models import association, balance, churn, clustering, kse100, recommendation

logger = logging.getLogger("alphaflow.api")

REQUIRED_BATCH_CHURN_COLS: tuple[str, ...] = (
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
)


def create_app(models_dir: Path | None = None) -> FastAPI:
    """Create and configure the AlphaFlow FastAPI application instance."""
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        store = ModelStore(models_dir=models_dir)
        store.load_all()
        application.state.model_store = store
        logger.info(
            "AlphaFlow API startup complete (%d/%d models loaded)",
            store.loaded_count,
            len(SERVED_TASKS),
        )
        yield
        logger.info("AlphaFlow API shutting down")

    application = FastAPI(
        title="AlphaFlow — Financial Intelligence Platform",
        description=(
            "End-to-end Economics & Finance ML serving API for customer churn prediction, "
            "balance regression, customer segmentation, association rules, product "
            "recommendations, and KSE-100 market forecasting."
        ),
        version="1.0.0",
        lifespan=lifespan,
    )

    @application.middleware("http")
    async def log_requests(request: Request, call_next):  # type: ignore[no-untyped-def]
        start = time.perf_counter()
        response = await call_next(request)
        duration_ms = round((time.perf_counter() - start) * 1000.0, 2)
        logger.info(
            "HTTP request completed",
            extra={
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": duration_ms,
            },
        )
        return response

    @application.exception_handler(ModelNotLoadedError)
    async def handle_model_not_loaded(_request: Request, exc: ModelNotLoadedError) -> JSONResponse:
        logger.error("Unavailable model requested: %s", exc.detail, extra={"task": exc.task})
        return JSONResponse(
            status_code=503,
            content={
                "error": "model_unavailable",
                "task": exc.task,
                "detail": exc.detail,
            },
        )

    @application.exception_handler(Exception)
    async def handle_unexpected_error(request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error on %s", request.url.path)
        return JSONResponse(
            status_code=500,
            content={"error": "internal_server_error", "detail": str(exc)},
        )

    def _store(request: Request) -> ModelStore:
        return request.app.state.model_store

    @application.get("/health", response_model=HealthResponse, tags=["System"])
    def health(request: Request) -> HealthResponse:
        """Report service readiness and active version for every ML task."""
        store = _store(request)
        raw_status = store.status_summary()
        models_map = {task: ModelStatus(**meta) for task, meta in raw_status.items()}
        all_loaded = store.loaded_count == len(SERVED_TASKS)
        return HealthResponse(
            status="ok" if all_loaded else "degraded",
            service="AlphaFlow",
            data_mode=get_settings().data_mode,
            loaded_models=store.loaded_count,
            total_models=len(SERVED_TASKS),
            models=models_map,
        )

    @application.post("/predict/churn", response_model=ChurnResponse, tags=["Bank Churn"])
    def predict_churn(payload: ChurnRequest, request: Request) -> ChurnResponse:
        """Predict binary churn and probability for a single bank customer."""
        artifact, _ = _store(request).get("churn")
        result = churn.predict([payload.to_feature_dict()], artifact=artifact)[0]
        return ChurnResponse(**result)

    @application.post(
        "/predict/churn/batch",
        response_model=BatchChurnResponse,
        tags=["Bank Churn"],
    )
    async def predict_churn_batch(
        request: Request,
        file: UploadFile = File(..., description="CSV file containing customer feature columns"),
    ) -> BatchChurnResponse:
        """Predict churn for a batch of customers uploaded as a CSV file."""
        artifact, _ = _store(request).get("churn")
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV file: {exc}") from exc

        if df.empty:
            raise HTTPException(status_code=400, detail="Uploaded CSV contains zero rows.")

        missing = [c for c in REQUIRED_BATCH_CHURN_COLS if c not in df.columns]
        if missing:
            raise HTTPException(
                status_code=400,
                detail=f"CSV is missing required columns: {missing}",
            )

        preds = churn.predict(df, artifact=artifact)
        items = [
            BatchChurnItem(
                row_index=idx,
                churn_prediction=p["churn_prediction"],
                churn_probability=p["churn_probability"],
            )
            for idx, p in enumerate(preds)
        ]
        return BatchChurnResponse(
            count=len(items),
            model_name=preds[0]["model_name"],
            model_version=preds[0]["model_version"],
            predictions=items,
        )

    @application.post(
        "/predict/balance",
        response_model=BalanceResponse,
        tags=["Bank Regression"],
    )
    def predict_balance(payload: BalanceRequest, request: Request) -> BalanceResponse:
        """Predict expected bank account balance from customer features."""
        artifact, _ = _store(request).get("balance")
        result = balance.predict([payload.to_feature_dict()], artifact=artifact)[0]
        return BalanceResponse(**result)

    @application.post("/segment", response_model=SegmentResponse, tags=["Segmentation"])
    def segment_customer(payload: SegmentRequest, request: Request) -> SegmentResponse:
        """Assign a bank customer to a learned KMeans behavioral segment."""
        artifact, _ = _store(request).get("clustering_bank")
        result = clustering.predict([payload.model_dump()], artifact=artifact)[0]
        return SegmentResponse(**result)

    @application.get(
        "/recommend/{customer_id}",
        response_model=RecommendationResponse,
        tags=["Recommendations"],
    )
    def recommend_for_customer(
        customer_id: str,
        request: Request,
        top_n: int = Query(default=5, ge=1, le=50),
    ) -> RecommendationResponse:
        """Return top-N product recommendations for a retail customer ID."""
        artifact, _ = _store(request).get("recommendation")
        result = recommendation.predict(customer_id, top_n=top_n, artifact=artifact)
        return RecommendationResponse(**result)

    @application.get(
        "/similar-items/{stock_code}",
        response_model=SimilarItemsResponse,
        tags=["Recommendations"],
    )
    def get_similar_items(
        stock_code: str,
        request: Request,
        top_n: int = Query(default=5, ge=1, le=50),
    ) -> SimilarItemsResponse:
        """Return top-N products most similar to ``stock_code`` by cosine similarity."""
        artifact, _ = _store(request).get("recommendation")
        try:
            result = recommendation.similar_items(stock_code, top_n=top_n, artifact=artifact)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return SimilarItemsResponse(**result)

    @application.get("/rules", response_model=AssociationRulesResponse, tags=["Association Rules"])
    def get_association_rules(
        request: Request,
        top_n: int = Query(default=20, ge=1, le=200),
        min_lift: float = Query(default=1.0, ge=0.0),
    ) -> AssociationRulesResponse:
        """Return top market-basket association rules ordered by lift."""
        artifact, _ = _store(request).get("association")
        result = association.predict(top_n=top_n, min_lift=min_lift, artifact=artifact)
        return AssociationRulesResponse(**result)

    @application.get(
        "/forecast/kse100",
        response_model=KseForecastResponse,
        tags=["Time Series"],
    )
    def forecast_kse100(
        request: Request,
        horizon: int = Query(default=5, ge=1, le=60),
    ) -> KseForecastResponse:
        """Forecast KSE-100 index closing levels for the next ``horizon`` trading days."""
        artifact, _ = _store(request).get("kse100")
        result = kse100.predict(horizon=horizon, artifact=artifact)
        return KseForecastResponse(**result)

    return application


app = create_app()
