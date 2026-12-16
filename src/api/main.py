"""FastAPI serving application for AlphaFlow (Pakistan Stock Exchange KSE-100)."""

from __future__ import annotations

import io
import logging
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from src.api.logging_config import configure_logging
from src.api.model_store import ModelStore
from src.api.schemas import (
    DISCLAIMER,
    MODEL_SKILL_NOTE,
    DirectionRequest,
    GenericAPIResponse,
    HealthResponse,
    RecommendRequest,
    StockFeaturePayload,
)
from src.config import get_settings
from src.features.engineering import STOCK_FEATURE_COLUMNS
from src.models import (
    association,
    classification,
    clustering,
    recommendation,
    regression,
    timeseries,
)

logger = logging.getLogger(__name__)
STATIC_DIR = Path(__file__).resolve().parent / "static"


def create_app(
    models_dir: Path | None = None,
    data_mode: str | None = None,
) -> FastAPI:
    """Create and configure the AlphaFlow FastAPI application."""
    cfg = get_settings()
    configure_logging(cfg.log_level)
    store = ModelStore(models_dir=models_dir, data_mode=data_mode, settings=cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        store.load_all()
        logger.info(
            "AlphaFlow API started (mode=%s, loaded=%d, missing=%d)",
            store.data_mode,
            len(store.loaded_versions),
            len(store.missing_models),
        )
        yield

    app = FastAPI(
        title="AlphaFlow — PSX KSE-100 ML API",
        description=(
            "End-to-End ML Deployment & MLOps API for the Pakistan Stock Exchange (KSE-100). "
            + DISCLAIMER
        ),
        version="0.3.0",
        lifespan=lifespan,
    )
    app.state.store = store
    if STATIC_DIR.exists():
        app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/", include_in_schema=False)
    def dashboard() -> FileResponse:
        return FileResponse(
            STATIC_DIR / "index.html",
            headers={"Cache-Control": "no-store, no-cache, must-revalidate"},
        )

    @app.get("/symbols", response_model=GenericAPIResponse)
    def list_symbols() -> GenericAPIResponse:
        if store.latest_features_df is None or store.latest_features_df.empty:
            raise HTTPException(status_code=503, detail="Latest stock features unavailable.")
        symbols = sorted(store.latest_features_df["symbol"].astype(str).unique().tolist())
        return GenericAPIResponse(data={"count": len(symbols), "symbols": symbols})

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        status = "ok" if not store.missing_models else "degraded"
        return HealthResponse(
            status=status,
            data_mode=store.data_mode,
            loaded_models=store.loaded_versions,
            missing_models=store.missing_models,
            last_data_refresh_utc=store.last_data_refresh_utc,
        )

    @app.get("/data/status", response_model=GenericAPIResponse)
    def data_status() -> GenericAPIResponse:
        if store.index_df is None or store.stocks_df is None:
            raise HTTPException(status_code=503, detail="Market datasets are not loaded.")
        payload = {
            "data_mode": store.data_mode,
            "last_data_refresh_utc": store.last_data_refresh_utc,
            "index_rows": int(len(store.index_df)),
            "index_date_range": [
                store.index_df["date"].min().strftime("%Y-%m-%d"),
                store.index_df["date"].max().strftime("%Y-%m-%d"),
            ],
            "stock_rows": int(len(store.stocks_df)),
            "unique_symbols": int(store.stocks_df["symbol"].nunique()),
            "stocks_date_range": [
                store.stocks_df["date"].min().strftime("%Y-%m-%d"),
                store.stocks_df["date"].max().strftime("%Y-%m-%d"),
            ],
        }
        return GenericAPIResponse(data=payload)

    @app.post("/predict/direction", response_model=GenericAPIResponse)
    def predict_direction(req: DirectionRequest) -> GenericAPIResponse:
        art, meta, _ = store.require("classification")
        if req.features is not None:
            df = pd.DataFrame([req.features.model_dump()])
            label = req.symbol.upper() if req.symbol else "CUSTOM"
        elif req.symbol is not None:
            if store.latest_features_df is None:
                raise HTTPException(status_code=503, detail="Latest stock features unavailable.")
            sym = req.symbol.upper().strip()
            row = store.latest_features_df[store.latest_features_df["symbol"] == sym]
            if row.empty:
                raise HTTPException(
                    status_code=404, detail=f"Symbol '{sym}' not in liquid universe"
                )
            df = row[STOCK_FEATURE_COLUMNS]
            label = sym
        else:
            raise HTTPException(
                status_code=422, detail="Provide either 'symbol' or 'features' in request body."
            )
        pred = classification.predict(art, df).iloc[0].to_dict()
        return GenericAPIResponse(
            data={"symbol": label, **pred},
            model_version=meta.get("version"),
        )

    @app.post("/predict/return", response_model=GenericAPIResponse)
    def predict_return(payload: StockFeaturePayload) -> GenericAPIResponse:
        art, meta, _ = store.require("regression")
        df = pd.DataFrame([payload.model_dump()])
        pred = regression.predict(art, df).iloc[0].to_dict()
        return GenericAPIResponse(data=pred, model_version=meta.get("version"))

    @app.post("/predict/direction/batch", response_model=GenericAPIResponse)
    async def predict_direction_batch(file: UploadFile = File(...)) -> GenericAPIResponse:
        art, meta, _ = store.require("classification")
        raw_bytes = await file.read()
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=f"Invalid CSV upload: {exc}") from exc

        if set(STOCK_FEATURE_COLUMNS).issubset(df.columns):
            preds = classification.predict(art, df[STOCK_FEATURE_COLUMNS])
            out = preds.copy()
            if "symbol" in df.columns:
                out.insert(0, "symbol", df["symbol"].astype(str).str.upper())
        elif "symbol" in df.columns and store.latest_features_df is not None:
            syms = df["symbol"].astype(str).str.upper().str.strip().tolist()
            matched = store.latest_features_df[store.latest_features_df["symbol"].isin(syms)]
            if matched.empty:
                raise HTTPException(status_code=404, detail="No uploaded symbols found in universe")
            preds = classification.predict(art, matched[STOCK_FEATURE_COLUMNS])
            out = pd.concat(
                [matched[["symbol"]].reset_index(drop=True), preds.reset_index(drop=True)], axis=1
            )
        else:
            raise HTTPException(
                status_code=422,
                detail="CSV must contain either all numeric feature columns or a 'symbol' column.",
            )

        return GenericAPIResponse(
            data={"count": len(out), "predictions": out.to_dict(orient="records")},
            model_version=meta.get("version"),
        )

    @app.get("/forecast/{symbol}", response_model=GenericAPIResponse)
    def forecast_symbol(
        symbol: str,
        horizon: int = Query(default=5, ge=1, le=30),
    ) -> GenericAPIResponse:
        art, meta, _ = store.require("timeseries")
        sym = symbol.upper().strip()
        if sym == "KSE100":
            hist = store.index_df
        elif store.stocks_df is not None:
            hist = store.stocks_df[store.stocks_df["symbol"] == sym]
        else:
            hist = None
        if hist is None or len(hist) < 55:
            raise HTTPException(
                status_code=404, detail=f"Insufficient history to forecast symbol '{sym}'"
            )
        fc = timeseries.predict(art, hist, horizon=horizon)
        return GenericAPIResponse(
            data={"symbol": sym, "horizon": horizon, "forecast": fc},
            model_version=meta.get("version"),
        )

    @app.get("/segments/{symbol}", response_model=GenericAPIResponse)
    def stock_segment(symbol: str) -> GenericAPIResponse:
        art, meta, _ = store.require("clustering")
        try:
            seg = clustering.predict(art, symbol)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return GenericAPIResponse(data=seg, model_version=meta.get("version"))

    @app.get("/similar-stocks/{symbol}", response_model=GenericAPIResponse)
    def similar_stocks(
        symbol: str,
        top_n: int = Query(default=5, ge=1, le=20),
    ) -> GenericAPIResponse:
        art, meta, _ = store.require("recommendation")
        try:
            peers = recommendation.predict(art, symbol, top_n=top_n)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return GenericAPIResponse(
            data={"symbol": symbol.upper().strip(), "similar_stocks": peers},
            model_version=meta.get("version"),
        )

    @app.post("/recommend", response_model=GenericAPIResponse)
    def recommend_stocks(req: RecommendRequest) -> GenericAPIResponse:
        art, meta, _ = store.require("recommendation")
        recs = recommendation.recommend_for_profile(
            art,
            risk_profile=req.risk_profile,
            holdings=req.holdings,
            top_n=req.top_n,
        )
        return GenericAPIResponse(
            data={"risk_profile": req.risk_profile, "recommendations": recs},
            model_version=meta.get("version"),
        )

    @app.get("/rules", response_model=GenericAPIResponse)
    def market_rules(
        limit: int = Query(default=20, ge=1, le=50),
        lead_lag_only: bool = Query(default=False),
    ) -> GenericAPIResponse:
        art, meta, _ = store.require("association")
        rules = association.predict(art, limit=limit, lead_lag_only=lead_lag_only)
        return GenericAPIResponse(
            data={"count": len(rules), "rules": rules},
            model_version=meta.get("version"),
        )

    @app.get("/signals/top", response_model=GenericAPIResponse)
    def top_signals(n: int = Query(default=10, ge=1, le=50)) -> GenericAPIResponse:
        reg_art, reg_meta, _ = store.require("regression")
        clf_art, _, _ = store.require("classification")
        if store.latest_features_df is None or store.latest_features_df.empty:
            raise HTTPException(status_code=503, detail="Latest stock features unavailable.")

        latest = store.latest_features_df.copy()
        reg_preds = regression.predict(reg_art, latest[STOCK_FEATURE_COLUMNS])
        clf_preds = classification.predict(clf_art, latest[STOCK_FEATURE_COLUMNS])
        combined = pd.concat(
            [
                latest[["symbol", "date", "close", "sector_name"]].reset_index(drop=True),
                reg_preds.reset_index(drop=True),
                clf_preds.reset_index(drop=True),
            ],
            axis=1,
        )
        combined["date"] = pd.to_datetime(combined["date"]).dt.strftime("%Y-%m-%d")
        top = combined.sort_values("predicted_return_5d", ascending=False).head(n)
        return GenericAPIResponse(
            data={
                "count": len(top),
                "model_skill_note": MODEL_SKILL_NOTE,
                "signals": top.to_dict(orient="records"),
            },
            model_version=reg_meta.get("version"),
        )

    @app.get("/backtest/summary", response_model=GenericAPIResponse)
    def backtest_summary() -> GenericAPIResponse:
        art, meta, _ = store.require("backtest")
        summary: dict[str, Any] = {**art["summary"], "model_skill_note": MODEL_SKILL_NOTE}
        return GenericAPIResponse(data=summary, model_version=meta.get("version"))

    return app


app = create_app()
