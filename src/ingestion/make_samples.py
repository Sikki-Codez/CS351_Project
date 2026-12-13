"""Generate the frozen small sample dataset in data/sample/ for offline tests and CI."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import pandas as pd

from src.config import Settings, get_settings

logger = logging.getLogger(__name__)

# 10 liquid, multi-sector KSE-100 bellwethers for deterministic offline testing & CI
DEFAULT_SAMPLE_SYMBOLS = [
    "OGDC",  # Oil & Gas Exploration
    "PPL",   # Oil & Gas Exploration
    "HBL",   # Commercial Banks
    "MEBL",  # Commercial Banks
    "UBL",   # Commercial Banks
    "LUCK",  # Cement
    "ENGRO", # Fertilizer / Conglomerate
    "FFC",   # Fertilizer
    "HUBC",  # Power Generation
    "SYS",   # Technology & Communication
]


def make_samples(
    settings: Settings | None = None,
    symbols: list[str] | None = None,
    years: int = 3,
) -> dict[str, object]:
    """Slice ~3 years of the KSE-100 index and ~10 stocks from data/processed/ into data/sample/."""
    cfg = settings or get_settings()
    index_path = cfg.processed_dir / "kse100_index.parquet"
    stocks_path = cfg.processed_dir / "kse100_stocks.parquet"
    constituents_path = cfg.processed_dir / "constituents.csv"

    if not index_path.exists() or not stocks_path.exists():
        raise FileNotFoundError(
            "Processed datasets not found. Run `python -m src.ingestion.pipeline` first."
        )

    index_df = pd.read_parquet(index_path)
    stocks_df = pd.read_parquet(stocks_path)
    constituents_df = pd.read_csv(constituents_path)

    index_df["date"] = pd.to_datetime(index_df["date"])
    stocks_df["date"] = pd.to_datetime(stocks_df["date"])

    max_date = min(index_df["date"].max(), stocks_df["date"].max())
    cutoff_date = max_date - pd.DateOffset(years=years)

    available = set(stocks_df["symbol"].unique())
    requested = symbols or DEFAULT_SAMPLE_SYMBOLS
    selected = [s for s in requested if s in available]

    # Top up to 10 symbols by longest available history if any default ticker is missing
    if len(selected) < 10:
        counts = (
            stocks_df.groupby("symbol")["date"]
            .count()
            .sort_values(ascending=False)
            .index.tolist()
        )
        for sym in counts:
            if sym not in selected:
                selected.append(sym)
            if len(selected) >= 10:
                break

    sample_index = (
        index_df.loc[index_df["date"] >= cutoff_date]
        .sort_values("date")
        .reset_index(drop=True)
    )
    sample_stocks = (
        stocks_df.loc[(stocks_df["symbol"].isin(selected)) & (stocks_df["date"] >= cutoff_date)]
        .sort_values(["symbol", "date"])
        .reset_index(drop=True)
    )
    sample_constituents = (
        constituents_df.loc[constituents_df["symbol"].isin(selected)]
        .sort_values("symbol")
        .reset_index(drop=True)
    )

    cfg.sample_dir.mkdir(parents=True, exist_ok=True)
    sample_index.to_csv(cfg.sample_dir / "kse100_index_sample.csv", index=False)
    sample_stocks.to_csv(cfg.sample_dir / "kse100_stocks_sample.csv", index=False)
    sample_constituents.to_csv(cfg.sample_dir / "constituents_sample.csv", index=False)

    summary = {
        "symbols": selected,
        "years": years,
        "date_min": sample_stocks["date"].min().strftime("%Y-%m-%d"),
        "date_max": sample_stocks["date"].max().strftime("%Y-%m-%d"),
        "index_rows": len(sample_index),
        "stock_rows": len(sample_stocks),
    }
    Path(cfg.sample_dir / "sample_metadata.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    logger.info("Sample dataset written to %s: %s", cfg.sample_dir, summary)
    return summary


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    make_samples()


if __name__ == "__main__":
    main()
