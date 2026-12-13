"""Central configuration for AlphaFlow using relative pathlib paths and env vars."""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _resolve_path(env_var: str, default_rel: str) -> Path:
    raw = os.getenv(env_var, default_rel)
    p = Path(raw)
    return p if p.is_absolute() else (PROJECT_ROOT / p)


@dataclass(frozen=True)
class Settings:
    """Application settings loaded from environment variables."""

    project_root: Path = PROJECT_ROOT
    data_mode: str = os.getenv("ALPHAFLOW_DATA_MODE", "full").lower()
    data_dir: Path = _resolve_path("ALPHAFLOW_DATA_DIR", "data")
    models_dir: Path = _resolve_path("ALPHAFLOW_MODELS_DIR", "models")
    docs_dir: Path = PROJECT_ROOT / "docs"
    experiments_dir: Path = PROJECT_ROOT / "experiments"

    psx_request_delay: float = float(os.getenv("PSX_REQUEST_DELAY_SECONDS", "0.5"))
    psx_max_retries: int = int(os.getenv("PSX_MAX_RETRIES", "3"))
    psx_backoff_factor: float = float(os.getenv("PSX_BACKOFF_FACTOR", "2.0"))
    psx_cache_ttl_hours: float = float(os.getenv("PSX_CACHE_TTL_HOURS", "12"))

    transaction_cost_bps: float = float(os.getenv("ALPHAFLOW_TRANSACTION_COST_BPS", "25.0"))
    discord_webhook_url: str = os.getenv("DISCORD_WEBHOOK_URL", "")
    log_level: str = os.getenv("LOG_LEVEL", "INFO")

    @property
    def raw_dir(self) -> Path:
        return self.data_dir / "raw"

    @property
    def processed_dir(self) -> Path:
        return self.data_dir / "processed"

    @property
    def sample_dir(self) -> Path:
        return self.data_dir / "sample"

    @property
    def cache_dir(self) -> Path:
        return self.data_dir / "cache"

    @property
    def historical_kse100_csv(self) -> Path:
        return self.raw_dir / "KSE100 200802023.csv"


def get_settings() -> Settings:
    """Return a fresh Settings instance reflecting current environment variables."""
    return Settings(
        data_mode=os.getenv("ALPHAFLOW_DATA_MODE", "full").lower(),
        data_dir=_resolve_path("ALPHAFLOW_DATA_DIR", "data"),
        models_dir=_resolve_path("ALPHAFLOW_MODELS_DIR", "models"),
        psx_request_delay=float(os.getenv("PSX_REQUEST_DELAY_SECONDS", "0.5")),
        psx_max_retries=int(os.getenv("PSX_MAX_RETRIES", "3")),
        psx_backoff_factor=float(os.getenv("PSX_BACKOFF_FACTOR", "2.0")),
        psx_cache_ttl_hours=float(os.getenv("PSX_CACHE_TTL_HOURS", "12")),
        transaction_cost_bps=float(os.getenv("ALPHAFLOW_TRANSACTION_COST_BPS", "25.0")),
        discord_webhook_url=os.getenv("DISCORD_WEBHOOK_URL", ""),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
    )
