"""Startup model store loading versioned artifacts once from ``models/<task>/latest.json``."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

from src.config import get_settings
from src.models.registry import load_latest_artifact

logger = logging.getLogger(__name__)

SERVED_TASKS: tuple[str, ...] = (
    "churn",
    "balance",
    "clustering_bank",
    "association",
    "recommendation",
    "kse100",
)


class ModelNotLoadedError(RuntimeError):
    """Raised when an API endpoint requests a model that is not loaded."""

    def __init__(self, task: str, detail: str | None = None) -> None:
        self.task = task
        self.detail = detail or (
            f"Model for task '{task}' is not loaded. "
            "Run 'python -m src.models.train_all --mode sample' and restart the API."
        )
        super().__init__(self.detail)


class ModelStore:
    """In-memory cache of the latest versioned artifact for each served ML task."""

    def __init__(self, models_dir: Path | None = None) -> None:
        self.models_dir: Path = models_dir or get_settings().models_dir
        self._artifacts: dict[str, dict[str, Any]] = {}
        self._info: dict[str, dict[str, Any]] = {}
        self._errors: dict[str, str] = {}

    def load_all(self, tasks: tuple[str, ...] = SERVED_TASKS) -> None:
        """Load each task's ``latest.json`` artifact once; record missing ones gracefully."""
        self._artifacts.clear()
        self._info.clear()
        self._errors.clear()

        for task in tasks:
            try:
                artifact, info = load_latest_artifact(task, models_dir=self.models_dir)
                if isinstance(artifact, dict):
                    artifact = {**artifact, "version": info["version"]}
                self._artifacts[task] = artifact
                self._info[task] = info
                logger.info(
                    "Loaded model artifact",
                    extra={"task": task, "version": info["version"]},
                )
            except Exception as exc:  # noqa: BLE001
                self._errors[task] = str(exc)
                logger.warning(
                    "Model artifact unavailable at startup: %s",
                    exc,
                    extra={"task": task},
                )

    def get(self, task: str) -> tuple[dict[str, Any], dict[str, Any]]:
        """Return ``(artifact, pointer_info)`` or raise ``ModelNotLoadedError``."""
        if task not in self._artifacts:
            raise ModelNotLoadedError(task)
        return self._artifacts[task], self._info[task]

    def status_summary(self, tasks: tuple[str, ...] = SERVED_TASKS) -> dict[str, dict[str, Any]]:
        """Return health metadata for every served task."""
        summary: dict[str, dict[str, Any]] = {}
        for task in tasks:
            if task in self._artifacts:
                info = self._info[task]
                art = self._artifacts[task]
                summary[task] = {
                    "loaded": True,
                    "version": info.get("version"),
                    "model_name": art.get("model_name") if isinstance(art, dict) else None,
                    "error": None,
                }
            else:
                summary[task] = {
                    "loaded": False,
                    "version": None,
                    "model_name": None,
                    "error": self._errors.get(task, "Artifact not found"),
                }
        return summary

    @property
    def loaded_count(self) -> int:
        """Number of successfully loaded model tasks."""
        return len(self._artifacts)
