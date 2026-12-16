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
    InvestPlanRequest,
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

    @app.get("/company/{symbol}", response_model=GenericAPIResponse)
    def company_live_lookup(
        symbol: str,
        horizon: int = Query(default=10, ge=1, le=30),
    ) -> GenericAPIResponse:
        """Fetch and analyze ANY PSX company on demand (preloaded or live via psx-data-reader)."""
        clf_art, clf_meta, _ = store.require("classification")
        reg_art, _, _ = store.require("regression")
        ts_art, _, _ = store.require("timeseries")

        sym = symbol.upper().strip()
        try:
            row_df, hist_df, fetched_live = store.fetch_company_live(sym)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(status_code=503, detail=f"Live PSX lookup failed: {exc}") from exc

        clf_pred = classification.predict(clf_art, row_df[STOCK_FEATURE_COLUMNS]).iloc[0].to_dict()
        reg_pred = regression.predict(reg_art, row_df[STOCK_FEATURE_COLUMNS]).iloc[0].to_dict()
        fc = timeseries.predict(ts_art, hist_df, horizon=horizon)

        # Optional cluster segment & similar peers (when present in clustered universe)
        segment: dict[str, Any] | None = None
        peers: list[dict[str, Any]] = []
        if "clustering" in store.artifacts:
            try:
                segment = clustering.predict(store.artifacts["clustering"], sym)
            except KeyError:
                segment = None
        if "recommendation" in store.artifacts:
            try:
                peers = recommendation.predict(store.artifacts["recommendation"], sym, top_n=4)
            except KeyError:
                peers = []

        latest = row_df.iloc[0]
        live_vol = float(reg_pred["predicted_volatility_5d"])
        if segment is None:
            style_label = (
                "Low-Vol Defensive"
                if live_vol < 0.28
                else "Balanced Growth"
                if live_vol < 0.42
                else "High-Beta Cyclical"
            )
            segment = {
                "symbol": sym,
                "cluster_label": style_label,
                "ann_volatility": round(live_vol, 4),
            }

        return GenericAPIResponse(
            data={
                "symbol": sym,
                "sector_name": str(latest.get("sector_name", "PSX Listed")),
                "date": pd.to_datetime(latest["date"]).strftime("%Y-%m-%d"),
                "close": round(float(latest["close"]), 2),
                "fetched_live": fetched_live,
                **clf_pred,
                **reg_pred,
                "segment": segment,
                "forecast": fc,
                "similar_stocks": peers,
            },
            model_version=clf_meta.get("version"),
        )

    @app.post("/market/refresh", response_model=GenericAPIResponse)
    def refresh_market_top_n(
        top_n: int = Query(default=25, ge=5, le=50),
    ) -> GenericAPIResponse:
        """Dynamically pick today's Top-N most actively traded KSE-100 companies from PSX."""
        try:
            info = store.refresh_daily_top10(top_n=top_n)
        except Exception as exc:  # noqa: BLE001
            raise HTTPException(
                status_code=503, detail=f"Live KSE-100 refresh failed: {exc}"
            ) from exc
        return GenericAPIResponse(data=info)

    @app.post("/invest/plan", response_model=GenericAPIResponse)
    def invest_plan(req: InvestPlanRequest) -> GenericAPIResponse:
        """Use ML models to recommend where to profit most and where NOT to invest."""
        reg_art, reg_meta, _ = store.require("regression")
        clf_art, _, _ = store.require("classification")
        if store.latest_features_df is None or store.latest_features_df.empty:
            raise HTTPException(status_code=503, detail="Latest market data unavailable.")

        latest = store.latest_features_df.copy()
        reg_preds = regression.predict(reg_art, latest[STOCK_FEATURE_COLUMNS])
        clf_preds = classification.predict(clf_art, latest[STOCK_FEATURE_COLUMNS])
        scored = pd.concat(
            [
                latest[["symbol", "date", "close", "sector_name"]].reset_index(drop=True),
                reg_preds.reset_index(drop=True),
                clf_preds.reset_index(drop=True),
            ],
            axis=1,
        )
        scored["date"] = pd.to_datetime(scored["date"]).dt.strftime("%Y-%m-%d")

        # Risk-adjusted profit score combining Random Forest return, up-probability & volatility
        vol_safe = scored["predicted_volatility_5d"].clip(lower=0.10)
        if req.risk_level == "conservative":
            vol_cap = float(scored["predicted_volatility_5d"].median())
            pool = scored[scored["predicted_volatility_5d"] <= vol_cap].copy()
            if len(pool) < req.top_n:
                pool = scored.copy()
            pool["invest_score"] = (
                pool["predicted_return_5d"] + 0.02 * (pool["prob_up_5d"] - 0.5)
            ) / vol_safe.loc[pool.index]
        elif req.risk_level == "moderate":
            pool = scored.copy()
            pool["invest_score"] = (
                pool["predicted_return_5d"] + 0.02 * (pool["prob_up_5d"] - 0.5)
            ) / (vol_safe**0.5)
        else:  # aggressive: pure maximum expected profit
            pool = scored.copy()
            pool["invest_score"] = pool["predicted_return_5d"] + 0.02 * (pool["prob_up_5d"] - 0.5)

        picks_df = pool.sort_values("invest_score", ascending=False).head(req.top_n).copy()
        picked_syms = set(picks_df["symbol"].tolist())

        # Weight budget toward higher-ranked expected profit picks (rank-weighted)
        n_picks = len(picks_df)
        raw_weights = [float(n_picks - i) for i in range(n_picks)]
        weight_sum = sum(raw_weights) or 1.0

        invest_in: list[dict[str, Any]] = []
        total_est_profit_pkr = 0.0
        for idx_i, (_, row) in enumerate(picks_df.iterrows()):
            alloc_pkr = round(req.budget_pkr * (raw_weights[idx_i] / weight_sum), 2)
            price = float(row["close"])
            shares = int(alloc_pkr // price) if price > 0 else 0
            pred_ret = float(row["predicted_return_5d"])
            est_profit = round(alloc_pkr * pred_ret, 2)
            total_est_profit_pkr += est_profit
            invest_in.append(
                {
                    "symbol": str(row["symbol"]),
                    "sector_name": str(row["sector_name"]),
                    "date": str(row["date"]),
                    "close": round(price, 2),
                    "allocated_pkr": alloc_pkr,
                    "estimated_shares": shares,
                    "expected_profit_pkr": est_profit,
                    "predicted_return_5d": round(pred_ret, 6),
                    "predicted_volatility_5d": round(float(row["predicted_volatility_5d"]), 6),
                    "predicted_direction": str(row["predicted_direction"]),
                    "prob_up_5d": round(float(row["prob_up_5d"]), 4),
                }
            )

        # Avoid list: lowest expected return / highest downside risk outside top picks
        avoid_pool = scored[~scored["symbol"].isin(picked_syms)].copy()
        avoid_pool["avoid_score"] = avoid_pool["predicted_return_5d"] - 0.05 * avoid_pool[
            "predicted_volatility_5d"
        ]
        avoid_df = avoid_pool.sort_values("avoid_score", ascending=True).head(req.top_n)
        avoid_list: list[dict[str, Any]] = []
        for _, row in avoid_df.iterrows():
            pred_ret = float(row["predicted_return_5d"])
            pred_vol = float(row["predicted_volatility_5d"])
            if pred_ret < 0:
                reason = "Expected to lose value over the next week."
            elif pred_vol >= 0.42:
                reason = "Price jumps around too wildly compared to its expected gain."
            else:
                reason = "Much weaker expected gain than our top picks."
            avoid_list.append(
                {
                    "symbol": str(row["symbol"]),
                    "sector_name": str(row["sector_name"]),
                    "date": str(row["date"]),
                    "close": round(float(row["close"]), 2),
                    "predicted_return_5d": round(pred_ret, 6),
                    "predicted_volatility_5d": round(pred_vol, 6),
                    "predicted_direction": str(row["predicted_direction"]),
                    "reason": reason,
                }
            )

        return GenericAPIResponse(
            data={
                "risk_level": req.risk_level,
                "budget_pkr": req.budget_pkr,
                "companies_scanned": int(len(scored)),
                "latest_date": str(scored["date"].max()),
                "total_estimated_5d_profit_pkr": round(total_est_profit_pkr, 2),
                "invest_in": invest_in,
                "avoid": avoid_list,
            },
            model_version=reg_meta.get("version"),
        )

    return app


app = create_app()
