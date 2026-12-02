"""Centralized configuration and relative path resolution for the platform.

All paths are derived relative to the repository root using ``pathlib.Path`` so
the codebase runs identically on Windows, Linux (GitHub Actions), and Docker.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT: Path = Path(__file__).resolve().parent.parent

# Load optional local .env without overriding already-set environment variables.
load_dotenv(PROJECT_ROOT / ".env", override=False)

BANK_IDENTIFIER_COLS: tuple[str, ...] = ("RowNumber", "CustomerId", "Surname")
BANK_LEAKAGE_COLS: tuple[str, ...] = ("Complain",)


@dataclass(frozen=True)
class Settings:
    """Immutable runtime settings loaded from environment variables."""

    project_root: Path
    data_mode: str
    bank_churn_filename: str
    online_retail_filename: str
    kse100_filename: str
    retail_default_country: str
    random_seed: int
    models_dir: Path
    experiments_dir: Path
    figures_dir: Path
    api_host: str
    api_port: int
    log_level: str
    prefect_api_url: str
    discord_webhook_url: str

    @property
    def raw_data_dir(self) -> Path:
        """Directory holding full raw datasets."""
        return self.project_root / "data" / "raw"

    @property
    def sample_data_dir(self) -> Path:
        """Directory holding reproducible lightweight sample datasets."""
        return self.project_root / "data" / "sample"

    def data_dir(self, mode: str | None = None) -> Path:
        """Return the dataset directory for ``mode`` ('raw' or 'sample')."""
        resolved_mode = (mode or self.data_mode).strip().lower()
        if resolved_mode == "raw":
            return self.raw_data_dir
        if resolved_mode == "sample":
            return self.sample_data_dir
        raise ValueError(f"Unsupported data mode '{resolved_mode}'. Use 'raw' or 'sample'.")

    def bank_churn_path(self, mode: str | None = None) -> Path:
        """Path to the Bank Customer Churn CSV for the requested mode."""
        return self.data_dir(mode) / self.bank_churn_filename

    def online_retail_path(self, mode: str | None = None) -> Path:
        """Path to the Online Retail CSV for the requested mode."""
        return self.data_dir(mode) / self.online_retail_filename

    def kse100_path(self, mode: str | None = None) -> Path:
        """Path to the KSE-100 daily index CSV for the requested mode."""
        return self.data_dir(mode) / self.kse100_filename

    def task_model_dir(self, task_name: str) -> Path:
        """Directory where versioned artifacts for a given ML task are stored."""
        return self.models_dir / task_name


def get_settings() -> Settings:
    """Build a fresh ``Settings`` instance from current environment variables."""
    models_rel = os.getenv("MODELS_DIR", "models")
    experiments_rel = os.getenv("EXPERIMENTS_DIR", "experiments")
    figures_rel = os.getenv("FIGURES_DIR", "docs/figures")

    models_path = Path(models_rel)
    if not models_path.is_absolute():
        models_path = PROJECT_ROOT / models_path

    experiments_path = Path(experiments_rel)
    if not experiments_path.is_absolute():
        experiments_path = PROJECT_ROOT / experiments_path

    figures_path = Path(figures_rel)
    if not figures_path.is_absolute():
        figures_path = PROJECT_ROOT / figures_path

    return Settings(
        project_root=PROJECT_ROOT,
        data_mode=os.getenv("DATA_MODE", "sample"),
        bank_churn_filename=os.getenv("BANK_CHURN_FILENAME", "Customer-Churn-Records.csv"),
        online_retail_filename=os.getenv("ONLINE_RETAIL_FILENAME", "Online_Retail.csv"),
        kse100_filename=os.getenv("KSE100_FILENAME", "KSE100 200802023.csv"),
        retail_default_country=os.getenv("RETAIL_DEFAULT_COUNTRY", "Germany"),
        random_seed=int(os.getenv("RANDOM_SEED", "42")),
        models_dir=models_path,
        experiments_dir=experiments_path,
        figures_dir=figures_path,
        api_host=os.getenv("API_HOST", "0.0.0.0"),
        api_port=int(os.getenv("API_PORT", "8000")),
        log_level=os.getenv("LOG_LEVEL", "INFO"),
        prefect_api_url=os.getenv("PREFECT_API_URL", "http://127.0.0.1:4200/api"),
        discord_webhook_url=os.getenv("DISCORD_WEBHOOK_URL", ""),
    )
