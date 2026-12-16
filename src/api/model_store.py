"""Startup model loader and market-data cache for FastAPI."""

from __future__ import annotations

import json
import logging
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import HTTPException

from src.config import Settings, get_settings
from src.features.engineering import build_stock_features, load_datasets
from src.ingestion.psx_reader import PSXDataReader
from src.ingestion.validation import validate_ohlcv
from src.models.registry import load_latest_model

logger = logging.getLogger(__name__)

ALL_TASKS = [
    "timeseries",
    "classification",
    "regression",
    "clustering",
    "pca",
    "association",
    "recommendation",
    "backtest",
]


class ModelStore:
    """Loads versioned model artifacts from `models/<task>/latest.json` and latest datasets."""

    def __init__(
        self,
        models_dir: Path | None = None,
        data_mode: str | None = None,
        settings: Settings | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.models_dir = models_dir or self.settings.models_dir
        self.data_mode = data_mode or self._detect_data_mode()
        self.artifacts: dict[str, Any] = {}
        self.metadata: dict[str, dict[str, Any]] = {}
        self.metrics: dict[str, dict[str, Any]] = {}
        self.loaded_versions: dict[str, str] = {}
        self.missing_models: list[str] = []
        self.last_data_refresh_utc: str | None = None

        self.index_df: pd.DataFrame | None = None
        self.stocks_df: pd.DataFrame | None = None
        self.latest_features_df: pd.DataFrame | None = None
        self._live_reader: PSXDataReader | None = None
        self._symbol_sectors: dict[str, str] = {}

    def _detect_data_mode(self) -> str:
        if (self.settings.processed_dir / "kse100_stocks.parquet").exists():
            return "full"
        return "sample"

    def load_all(self) -> None:
        """Load all available promoted models and latest market features at startup."""
        self.artifacts.clear()
        self.metadata.clear()
        self.metrics.clear()
        self.loaded_versions.clear()
        self.missing_models.clear()

        for task in ALL_TASKS:
            try:
                art, meta, met = load_latest_model(task, models_dir=self.models_dir)
                self.artifacts[task] = art
                self.metadata[task] = meta
                self.metrics[task] = met
                self.loaded_versions[task] = str(meta.get("version", "unknown"))
            except FileNotFoundError:
                self.missing_models.append(task)
                logger.warning("Model artifact missing for task '%s'", task)

        self._load_data()

    def _load_data(self) -> None:
        meta_path = (
            self.settings.processed_dir / "ingestion_metadata.json"
            if self.data_mode == "full"
            else self.settings.sample_dir / "sample_metadata.json"
        )
        if meta_path.exists():
            info = json.loads(meta_path.read_text(encoding="utf-8"))
            self.last_data_refresh_utc = info.get("refreshed_at_utc") or info.get("date_max")

        try:
            self.index_df, self.stocks_df, _ = load_datasets(
                mode=self.data_mode, settings=self.settings
            )
            pooled, _ = build_stock_features(
                self.stocks_df,
                self.index_df,
                horizon=5,
                mode=self.data_mode,
                drop_missing_targets=False,
            )
            self.latest_features_df = (
                pooled.sort_values("date").groupby("symbol", as_index=False).last()
            )
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not preload market datasets (%s): %s", self.data_mode, exc)

    def _get_live_reader(self) -> PSXDataReader:
        if self._live_reader is None:
            self._live_reader = PSXDataReader()
        return self._live_reader

    def _lookup_sector(self, symbol: str) -> str:
        sym = symbol.upper().strip()
        if sym in self._symbol_sectors:
            return self._symbol_sectors[sym]
        try:
            tickers_df = self._get_live_reader().tickers()
            if not tickers_df.empty and "symbol" in tickers_df.columns:
                sec_col = "sector_name" if "sector_name" in tickers_df.columns else None
                for _, row in tickers_df.iterrows():
                    s = str(row["symbol"]).upper().strip()
                    self._symbol_sectors[s] = str(row[sec_col]) if sec_col else "PSX Listed"
        except Exception as exc:  # noqa: BLE001
            logger.warning("Could not load live PSX sector metadata: %s", exc)
        return self._symbol_sectors.get(sym, "PSX Listed")

    def fetch_company_live(
        self,
        symbol: str,
        lookback_days: int = 160,
    ) -> tuple[pd.DataFrame, pd.DataFrame, bool]:
        """Return (latest_feature_row, history_df, fetched_live) for ANY PSX symbol.

        Uses in-memory preloaded data when available; otherwise fetches live OHLCV
        on demand from official PSX Data Portal via `PSXDataReader`.
        """
        sym = symbol.upper().strip()
        if self.latest_features_df is not None and self.stocks_df is not None:
            existing_row = self.latest_features_df[self.latest_features_df["symbol"] == sym]
            existing_hist = self.stocks_df[self.stocks_df["symbol"] == sym]
            if not existing_row.empty and len(existing_hist) >= 55:
                return existing_row.copy(), existing_hist.copy(), False

        if os.getenv("ALPHAFLOW_OFFLINE", "").lower() in {"1", "true", "yes"}:
            raise KeyError(f"Symbol '{sym}' not in preloaded universe (offline mode)")

        if self.index_df is None or self.index_df.empty:
            raise RuntimeError("KSE-100 index dataset is not loaded.")

        reader = self._get_live_reader()
        today = date.today()
        start_dt = today - timedelta(days=lookback_days)
        raw_df = reader.stocks(sym, start=start_dt, end=today)
        if raw_df.empty or len(raw_df) < 55:
            raise KeyError(f"Symbol '{sym}' not found on PSX or has insufficient recent history")

        raw_df["symbol"] = sym
        raw_df["sector_name"] = self._lookup_sector(sym)
        raw_df["source"] = "psx_data_reader"
        clean_hist, _ = validate_ohlcv(raw_df)
        if len(clean_hist) < 55:
            raise KeyError(f"Symbol '{sym}' has insufficient valid history after OHLCV validation")

        # Refresh recent KSE-100 index dates if needed so market context merges cleanly
        idx_df = self.index_df
        if clean_hist["date"].max() > idx_df["date"].max():
            try:
                live_idx = reader.stocks("KSE100", start=idx_df["date"].max().date(), end=today)
                if not live_idx.empty:
                    live_idx["symbol"] = "KSE100"
                    live_idx["source"] = "psx_data_reader"
                    merged_idx = pd.concat([idx_df, live_idx], ignore_index=True)
                    merged_idx = merged_idx.sort_values("date").drop_duplicates("date", keep="last")
                    idx_df, _ = validate_ohlcv(merged_idx)
                    self.index_df = idx_df
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not refresh live KSE-100 index tail: %s", exc)

        pooled, _ = build_stock_features(
            clean_hist,
            idx_df,
            horizon=5,
            mode=self.data_mode,
            drop_missing_targets=False,
            skip_liquidity_filter=True,
        )
        if pooled.empty:
            raise KeyError(f"Could not build causal features for symbol '{sym}'")

        latest_row = pooled.sort_values("date").tail(1).copy()

        # Cache in memory so repeat inspections are instantaneous
        if self.stocks_df is not None:
            others = self.stocks_df[self.stocks_df["symbol"] != sym]
            self.stocks_df = pd.concat([others, clean_hist], ignore_index=True)
        else:
            self.stocks_df = clean_hist

        if self.latest_features_df is not None:
            others_f = self.latest_features_df[self.latest_features_df["symbol"] != sym]
            self.latest_features_df = pd.concat([others_f, latest_row], ignore_index=True)
        else:
            self.latest_features_df = latest_row

        return latest_row, clean_hist, True

    def refresh_daily_top10(self, top_n: int = 25, lookback_days: int = 160) -> dict[str, Any]:
        """Dynamically pick today's Top-N most active KSE-100 companies from live PSX board."""
        from concurrent.futures import ThreadPoolExecutor, as_completed

        reader = self._get_live_reader()
        board = reader.index_constituents("KSE100")
        if board.empty or "symbol" not in board.columns:
            raise RuntimeError("Could not fetch live KSE-100 constituents board from PSX.")

        work = board.copy()
        vol_col = next((c for c in work.columns if "vol" in c.lower()), None)
        if vol_col:
            cleaned_vol = work[vol_col].astype(str).str.replace(",", "", regex=False).str.strip()
            work["_vol_num"] = pd.to_numeric(cleaned_vol, errors="coerce").fillna(0.0)
            work = work.sort_values("_vol_num", ascending=False)

        top_symbols = work["symbol"].astype(str).str.upper().str.strip().head(top_n).tolist()
        today = date.today()
        start_dt = today - timedelta(days=lookback_days)

        # Warm sector lookup once before parallel downloads
        if top_symbols:
            self._lookup_sector(top_symbols[0])

        # Refresh KSE-100 index tail first
        if self.index_df is not None:
            try:
                live_idx = reader.stocks("KSE100", start=start_dt, end=today)
                if not live_idx.empty:
                    live_idx["symbol"] = "KSE100"
                    live_idx["source"] = "psx_data_reader"
                    merged_idx = pd.concat([self.index_df, live_idx], ignore_index=True)
                    merged_idx = merged_idx.sort_values("date").drop_duplicates("date", keep="last")
                    self.index_df, _ = validate_ohlcv(merged_idx)
            except Exception as exc:  # noqa: BLE001
                logger.warning("Could not refresh KSE-100 index during Top-N refresh: %s", exc)

        def _fetch_one(sym: str) -> tuple[str, pd.DataFrame | None]:
            try:
                df = reader.stocks(sym, start=start_dt, end=today)
                if not df.empty and len(df) >= 55:
                    df["symbol"] = sym
                    df["sector_name"] = self._lookup_sector(sym)
                    df["source"] = "psx_data_reader"
                    return sym, df
            except Exception as exc:  # noqa: BLE001
                logger.warning("Skipping %s during live Top-N refresh: %s", sym, exc)
            return sym, None

        frames: list[pd.DataFrame] = []
        loaded_syms: list[str] = []
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = [pool.submit(_fetch_one, s) for s in top_symbols]
            for fut in as_completed(futs):
                sym, df = fut.result()
                if df is not None:
                    frames.append(df)
                    loaded_syms.append(sym)

        if not frames or self.index_df is None:
            raise RuntimeError("Failed to download live history for today's Top-N KSE-100 stocks.")

        combined = pd.concat(frames, ignore_index=True)
        clean_stocks, _ = validate_ohlcv(combined)
        pooled, _ = build_stock_features(
            clean_stocks,
            self.index_df,
            horizon=5,
            mode=self.data_mode,
            drop_missing_targets=False,
            skip_liquidity_filter=True,
        )
        self.stocks_df = clean_stocks
        self.latest_features_df = (
            pooled.sort_values("date").groupby("symbol", as_index=False).last()
        )
        self.last_data_refresh_utc = datetime.now(UTC).isoformat()

        latest_date = (
            self.latest_features_df["date"].max().strftime("%Y-%m-%d")
            if not self.latest_features_df.empty
            else today.strftime("%Y-%m-%d")
        )
        return {
            "refreshed_at_utc": self.last_data_refresh_utc,
            "latest_date": latest_date,
            "count": len(loaded_syms),
            "symbols": sorted(loaded_syms),
        }

    def require(self, task: str) -> tuple[Any, dict[str, Any], dict[str, Any]]:
        """Return loaded (artifact, metadata, metrics) or raise HTTP 503 if missing."""
        if task not in self.artifacts:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model '{task}' is not loaded. Models are gitignored; run "
                    "`python -m src.models.train_all --mode sample` (or `--mode full`) first."
                ),
            )
        return self.artifacts[task], self.metadata[task], self.metrics[task]
