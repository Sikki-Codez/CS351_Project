"""Versioned model artifact persistence and 'latest' pointer management.

Artifacts are stored under ``models/<task>/<version>/`` with:
- ``artifact.joblib`` (or additional files such as ``keras_model.keras``)
- ``metrics.json``
- ``metadata.json``

A JSON pointer file ``models/<task>/latest.json`` tracks the active version so
loading works identically on Windows, Linux, and Docker without OS symlinks.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import joblib

from src.config import get_settings


def generate_version() -> str:
    """Return a sortable UTC timestamp version identifier."""
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def _to_json_safe(obj: Any) -> Any:
    """Recursively convert numpy/path objects into JSON-serializable primitives."""
    if isinstance(obj, dict):
        return {str(k): _to_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_to_json_safe(v) for v in obj]
    if isinstance(obj, Path):
        return str(obj)
    if hasattr(obj, "item"):
        return obj.item()
    return obj


def save_versioned_artifact(
    task: str,
    artifact: Any,
    metrics: dict[str, Any],
    *,
    metadata: dict[str, Any] | None = None,
    version: str | None = None,
    models_dir: Path | None = None,
    set_latest: bool = True,
) -> tuple[str, Path]:
    """Persist a model artifact, metrics, and metadata under a versioned folder.

    Args:
        task: Logical ML task name (e.g. ``"churn"``, ``"balance"``, ``"kse100"``).
        artifact: Picklable Python object (pipeline, bundle dict, etc.).
        metrics: Evaluation metrics dictionary saved to ``metrics.json``.
        metadata: Optional metadata dictionary (model name, data mode, features).
        version: Optional explicit version string; defaults to UTC timestamp.
        models_dir: Optional base models directory override (useful in tests).
        set_latest: Whether to update ``models/<task>/latest.json``.

    Returns:
        Tuple of ``(version, version_dir)``.
    """
    base_dir = models_dir or get_settings().models_dir
    task_dir = base_dir / task
    ver = version or generate_version()
    version_dir = task_dir / ver
    version_dir.mkdir(parents=True, exist_ok=True)

    artifact_file = version_dir / "artifact.joblib"
    joblib.dump(artifact, artifact_file)

    safe_metrics = _to_json_safe(metrics)
    (version_dir / "metrics.json").write_text(
        json.dumps(safe_metrics, indent=2),
        encoding="utf-8",
    )

    safe_meta = _to_json_safe(metadata or {})
    safe_meta["task"] = task
    safe_meta["version"] = ver
    (version_dir / "metadata.json").write_text(
        json.dumps(safe_meta, indent=2),
        encoding="utf-8",
    )

    if set_latest:
        pointer = {
            "task": task,
            "version": ver,
            "artifact_file": "artifact.joblib",
            "metrics": safe_metrics,
            "metadata": safe_meta,
        }
        (task_dir / "latest.json").write_text(
            json.dumps(pointer, indent=2),
            encoding="utf-8",
        )

    return ver, version_dir


def get_latest_info(task: str, *, models_dir: Path | None = None) -> dict[str, Any]:
    """Read the ``latest.json`` pointer dictionary for ``task``."""
    base_dir = models_dir or get_settings().models_dir
    pointer_path = base_dir / task / "latest.json"
    if not pointer_path.exists():
        raise FileNotFoundError(
            f"No trained model pointer found for task '{task}' at {pointer_path}. "
            "Run `python -m src.models.train_all` first."
        )
    return json.loads(pointer_path.read_text(encoding="utf-8"))


def load_latest_artifact(
    task: str,
    *,
    models_dir: Path | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Load the latest versioned artifact and its pointer info for ``task``."""
    base_dir = models_dir or get_settings().models_dir
    info = get_latest_info(task, models_dir=base_dir)
    version_dir = base_dir / task / info["version"]
    artifact_path = version_dir / info.get("artifact_file", "artifact.joblib")
    if not artifact_path.exists():
        raise FileNotFoundError(f"Artifact file missing: {artifact_path}")
    artifact = joblib.load(artifact_path)
    return artifact, info

