"""Versioned local model registry storing artifacts under models/<task>/<UTC_version>/."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import joblib

from src.config import get_settings


def _utc_version() -> str:
    return datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")


def save_model_artifact(
    task: str,
    artifact: Any,
    metrics: dict[str, Any],
    metadata: dict[str, Any],
    models_dir: Path | None = None,
    promote_latest: bool = True,
) -> Path:
    """Save a model artifact, metrics.json, and metadata.json under models/<task>/<UTC_version>/."""
    base = (models_dir or get_settings().models_dir) / task
    version = _utc_version()
    version_dir = base / version
    version_dir.mkdir(parents=True, exist_ok=True)

    artifact_path = version_dir / "artifact.joblib"
    joblib.dump(artifact, artifact_path)

    full_metadata = {
        "task": task,
        "version": version,
        "saved_at_utc": datetime.now(UTC).isoformat(),
        **metadata,
    }
    (version_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    (version_dir / "metadata.json").write_text(
        json.dumps(full_metadata, indent=2), encoding="utf-8"
    )

    if promote_latest:
        latest_payload = {
            "task": task,
            "version": version,
            "artifact_relpath": f"{version}/artifact.joblib",
            "metrics_relpath": f"{version}/metrics.json",
            "metadata_relpath": f"{version}/metadata.json",
            "updated_at_utc": datetime.now(UTC).isoformat(),
        }
        (base / "latest.json").write_text(json.dumps(latest_payload, indent=2), encoding="utf-8")

    return version_dir


def load_latest_model(
    task: str,
    models_dir: Path | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any]]:
    """Load the latest promoted artifact, metadata, and metrics for a given task."""
    base = (models_dir or get_settings().models_dir) / task
    latest_path = base / "latest.json"
    if not latest_path.exists():
        raise FileNotFoundError(f"No promoted model found for task '{task}' at {latest_path}")

    latest = json.loads(latest_path.read_text(encoding="utf-8"))
    artifact = joblib.load(base / latest["artifact_relpath"])
    metadata = json.loads((base / latest["metadata_relpath"]).read_text(encoding="utf-8"))
    metrics = json.loads((base / latest["metrics_relpath"]).read_text(encoding="utf-8"))
    return artifact, metadata, metrics
