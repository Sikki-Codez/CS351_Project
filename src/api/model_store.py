"""Startup model loader and market-data cache for FastAPI."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import pandas as pd
from fastapi import HTTPException

from src.config import Settings, get_settings
from src.features.engineering import build_stock_features, load_datasets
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
