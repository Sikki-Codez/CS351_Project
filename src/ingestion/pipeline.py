"""End-to-end ingestion pipeline: historical KSE-100 CSV + live PSX API -> validated dataset."""

from __future__ import annotations

import argparse
import json
import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import UTC, datetime

import pandas as pd

from src.config import Settings, get_settings
from src.ingestion.datasource import (
    CachedOnlyDataSource,
    DataSource,
    FallbackChainDataSource,
    PSXDataReaderSource,
    PSXDataSource,
)
from src.ingestion.historical_csv import load_historical_kse100_csv
from src.ingestion.validation import ValidationReport, assert_ohlcv_valid, validate_ohlcv

logger = logging.getLogger(__name__)


def _normalize_api_ohlcv(df: pd.DataFrame, symbol: str, source: str = "psxdata") -> pd.DataFrame:
    """Normalize a raw DataFrame returned by a DataSource into canonical OHLCV columns."""
    if df is None or df.empty:
        return pd.DataFrame(
            columns=["date", "symbol", "open", "high", "low", "close", "volume", "source"]
        )
    work = df.copy()
    work.columns = [str(c).lower().strip() for c in work.columns]
    if "date" not in work.columns and work.index.name and "date" in str(work.index.name).lower():
        work = work.reset_index()
        work.columns = [str(c).lower().strip() for c in work.columns]
    work["symbol"] = symbol.upper().strip()
    if "volume" not in work.columns:
        work["volume"] = 0.0
    work["source"] = source
    keep = ["date", "symbol", "open", "high", "low", "close", "volume", "source"]
    return work[[c for c in keep if c in work.columns]].copy()


def merge_index_history(
    historical_df: pd.DataFrame,
    live_index_df: pd.DataFrame,
) -> pd.DataFrame:
    """Merge historical KSE-100 CSV with live PSX KSE-100 index data.

    On overlapping dates, official live PSX data (`psxdata`) takes precedence over
    the historical CSV because it has uniform OHLCV alignment and fills the 2021–2022 gap.
    """
    frames = []
    if historical_df is not None and not historical_df.empty:
        h = historical_df.copy()
        h["_priority"] = 0
        frames.append(h)
    if live_index_df is not None and not live_index_df.empty:
        live = live_index_df.copy()
        live["_priority"] = 1
        frames.append(live)
    if not frames:
        raise ValueError("Both historical and live KSE-100 DataFrames are empty")

    combined = pd.concat(frames, ignore_index=True)
    combined["date"] = pd.to_datetime(combined["date"], errors="coerce").dt.normalize()
    combined = combined.sort_values(["date", "_priority"], kind="mergesort")
    combined = combined.drop_duplicates(subset=["date"], keep="last")
    combined = combined.drop(columns=["_priority"]).reset_index(drop=True)
    return combined


def build_default_datasource(settings: Settings, offline: bool = False) -> DataSource:
    """Create the default DataSource (`psx-data-reader` primary, `psxdata` & cache fallbacks)."""
    cached = CachedOnlyDataSource(settings.cache_dir)
    if offline:
        return cached
    reader_primary = PSXDataReaderSource(
        cache_dir=settings.cache_dir,
        request_delay=settings.psx_request_delay,
        max_retries=settings.psx_max_retries,
        backoff_factor=settings.psx_backoff_factor,
        cache_ttl_hours=settings.psx_cache_ttl_hours,
    )
    psxdata_backup = PSXDataSource(
        cache_dir=settings.cache_dir,
        request_delay=settings.psx_request_delay,
        max_retries=settings.psx_max_retries,
        backoff_factor=settings.psx_backoff_factor,
        cache_ttl_hours=settings.psx_cache_ttl_hours,
    )
    return FallbackChainDataSource([reader_primary, psxdata_backup, cached])


def _fetch_constituents_with_sectors(datasource: DataSource) -> pd.DataFrame:
    constituents = datasource.get_index_constituents("KSE100").copy()
    constituents["symbol"] = constituents["symbol"].astype(str).str.upper().str.strip()
    try:
        symbols_meta = datasource.get_symbol_metadata().copy()
        if not symbols_meta.empty and "symbol" in symbols_meta.columns:
            symbols_meta["symbol"] = symbols_meta["symbol"].astype(str).str.upper().str.strip()
            meta_cols = [c for c in ["symbol", "sector_name"] if c in symbols_meta.columns]
            constituents = constituents.merge(
                symbols_meta[meta_cols].drop_duplicates("symbol"),
                on="symbol",
                how="left",
            )
    except Exception as exc:  # noqa: BLE001
        logger.warning("Could not enrich constituents with sector_name: %s", exc)
    if "sector_name" not in constituents.columns:
        constituents["sector_name"] = "UNKNOWN"
    constituents["sector_name"] = constituents["sector_name"].fillna("UNKNOWN")
    return constituents


def run_ingestion(
    settings: Settings | None = None,
    datasource: DataSource | None = None,
    start_date: str = "2015-01-01",
    end_date: str | None = None,
    max_symbols: int | None = None,
    max_workers: int = 3,
    offline: bool = False,
) -> dict[str, object]:
    """Execute the full Stage 1 ingestion & validation pipeline and save processed outputs."""
    cfg = settings or get_settings()
    ds = datasource or build_default_datasource(cfg, offline=offline)
    end_str = end_date or datetime.now(UTC).strftime("%Y-%m-%d")

    cfg.processed_dir.mkdir(parents=True, exist_ok=True)

    # 1. Historical KSE-100 CSV
    logger.info("Loading historical KSE-100 CSV from %s", cfg.historical_kse100_csv)
    hist_index = load_historical_kse100_csv(cfg.historical_kse100_csv)

    # 2. Live KSE-100 index history
    live_index = pd.DataFrame()
    try:
        raw_live_idx = ds.get_stock_history("KSE100", start=start_date, end=end_str)
        live_index = _normalize_api_ohlcv(raw_live_idx, "KSE100", source="psxdata")
        logger.info("Fetched %d live KSE-100 index rows", len(live_index))
    except Exception as exc:  # noqa: BLE001
        logger.warning("Live KSE-100 index fetch failed, using historical CSV only: %s", exc)

    merged_index = merge_index_history(hist_index, live_index)
    valid_index, index_report = validate_ohlcv(merged_index)
    assert_ohlcv_valid(valid_index)

    # 3. KSE-100 constituents + sector metadata
    constituents = _fetch_constituents_with_sectors(ds)
    symbols = constituents["symbol"].dropna().unique().tolist()
    if max_symbols is not None:
        symbols = symbols[:max_symbols]
    logger.info("Fetching daily OHLCV for %d KSE-100 constituents...", len(symbols))

    # 4. Per-stock OHLCV download (polite bounded concurrency)
    stock_frames: list[pd.DataFrame] = []
    failed_symbols: list[dict[str, str]] = []
    short_history_symbols: list[str] = []

    def _fetch_one(sym: str) -> tuple[str, pd.DataFrame | None, str | None]:
        try:
            raw = ds.get_stock_history(sym, start=start_date, end=end_str)
            norm = _normalize_api_ohlcv(raw, sym, source="psxdata")
            return sym, norm, None
        except Exception as exc:  # noqa: BLE001
            return sym, None, str(exc)

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futures = {pool.submit(_fetch_one, sym): sym for sym in symbols}
        for idx_done, fut in enumerate(as_completed(futures), start=1):
            sym, frame, err = fut.result()
            if err is not None or frame is None or frame.empty:
                failed_symbols.append({"symbol": sym, "error": err or "empty response"})
            else:
                if len(frame) < 250:
                    short_history_symbols.append(sym)
                stock_frames.append(frame)
            if idx_done % 20 == 0 or idx_done == len(symbols):
                logger.info("Progress: %d/%d constituents fetched", idx_done, len(symbols))

    if not stock_frames:
        raise RuntimeError("No constituent stock histories could be fetched.")

    raw_stocks = pd.concat(stock_frames, ignore_index=True)
    valid_stocks, stocks_report = validate_ohlcv(raw_stocks)
    assert_ohlcv_valid(valid_stocks)

    # Attach sector_name to stocks for downstream ML tasks
    sector_map = constituents.set_index("symbol")["sector_name"].to_dict()
    valid_stocks["sector_name"] = valid_stocks["symbol"].map(sector_map).fillna("UNKNOWN")

    # 5. Persist processed datasets
    index_parquet = cfg.processed_dir / "kse100_index.parquet"
    index_csv = cfg.processed_dir / "kse100_index.csv"
    stocks_parquet = cfg.processed_dir / "kse100_stocks.parquet"
    constituents_csv = cfg.processed_dir / "constituents.csv"
    metadata_json = cfg.processed_dir / "ingestion_metadata.json"

    valid_index.to_parquet(index_parquet, index=False)
    valid_index.to_csv(index_csv, index=False)
    valid_stocks.to_parquet(stocks_parquet, index=False)
    constituents.to_csv(constituents_csv, index=False)

    metadata: dict[str, object] = {
        "refreshed_at_utc": datetime.now(UTC).isoformat(),
        "start_date_requested": start_date,
        "end_date_requested": end_str,
        "constituents_requested": len(symbols),
        "constituents_succeeded": int(valid_stocks["symbol"].nunique()),
        "constituents_failed": failed_symbols,
        "short_history_symbols_lt_250d": sorted(short_history_symbols),
        "index_validation": _report_dict(index_report),
        "stocks_validation": _report_dict(stocks_report),
    }
    metadata_json.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    logger.info(
        "Ingestion complete: index=%d rows (%s..%s), stocks=%d rows across %d tickers (%d failed)",
        len(valid_index),
        index_report.date_min,
        index_report.date_max,
        len(valid_stocks),
        stocks_report.symbols_count,
        len(failed_symbols),
    )
    return metadata


def _report_dict(report: ValidationReport) -> dict[str, object]:
    return report.to_dict()


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run AlphaFlow PSX data ingestion pipeline.")
    parser.add_argument("--start", default="2015-01-01", help="Start date (YYYY-MM-DD)")
    parser.add_argument("--end", default=None, help="End date (YYYY-MM-DD), defaults to today")
    parser.add_argument("--max-symbols", type=int, default=None, help="Optional cap on symbols")
    parser.add_argument("--workers", type=int, default=3, help="Concurrent polite fetch workers")
    parser.add_argument("--offline", action="store_true", help="Use cached data only")
    args = parser.parse_args()

    run_ingestion(
        start_date=args.start,
        end_date=args.end,
        max_symbols=args.max_symbols,
        max_workers=args.workers,
        offline=args.offline,
    )


if __name__ == "__main__":
    main()
