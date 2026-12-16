"""Offline unit tests for Stage 1 ingestion, cleaning, validation, and DataSource fallback."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest

from src.config import get_settings
from src.ingestion.datasource import (
    CachedOnlyDataSource,
    DataSource,
    FallbackChainDataSource,
)
from src.ingestion.historical_csv import load_historical_kse100_csv
from src.ingestion.pipeline import merge_index_history
from src.ingestion.validation import assert_ohlcv_valid, validate_ohlcv


class _FailingDataSource(DataSource):
    def get_index_constituents(self, index_name: str = "KSE100") -> pd.DataFrame:
        raise ConnectionError("simulated primary failure")

    def get_symbol_metadata(self) -> pd.DataFrame:
        raise ConnectionError("simulated primary failure")

    def get_stock_history(
        self, symbol: str, start: str | None = None, end: str | None = None
    ) -> pd.DataFrame:
        raise ConnectionError("simulated primary failure")

    def get_quote(self, symbol: str) -> pd.DataFrame:
        raise ConnectionError("simulated primary failure")


def test_load_historical_kse100_csv_handles_mixed_schemas(tmp_path: Path) -> None:
    csv_text = (
        "Date,Price,Open,High,Low,Vol.,Change %\n"
        '2/28/2023,"40,510.37","40,784.13","40,810.04","40,436.36",,-0.67%\n'
        '2/27/2023,"40,784.13","40,707.76","40,820.09","40,616.60",,0.19%\n'
        '23-Feb-21,"31,722.16","31,800.90","31,597.31","31,626.19",-21.38,"718,191,025"\n'
        '22-Feb-21,"31,874.78","31,958.58","31,612.55","31,647.57",-203.61,"721,952,658"\n'
    )
    csv_path = tmp_path / "kse_test.csv"
    csv_path.write_text(csv_text, encoding="utf-8")

    df = load_historical_kse100_csv(csv_path)
    assert len(df) == 4
    assert df["date"].is_monotonic_increasing
    assert df["symbol"].unique().tolist() == ["KSE100"]

    # Check legacy schema remapping (22-Feb-21): O=31874.78, H=31958.58, L=31612.55, C=31647.57
    first = df.iloc[0]
    assert first["date"] == pd.Timestamp("2021-02-22")
    assert first["open"] == pytest.approx(31874.78)
    assert first["high"] == pytest.approx(31958.58)
    assert first["low"] == pytest.approx(31612.55)
    assert first["close"] == pytest.approx(31647.57)
    assert first["volume"] == pytest.approx(721952658.0)

    # Check modern schema (2/28/2023): close=40510.37, volume=0.0
    last = df.iloc[-1]
    assert last["date"] == pd.Timestamp("2023-02-28")
    assert last["close"] == pytest.approx(40510.37)
    assert last["volume"] == 0.0


def test_validate_ohlcv_cleans_and_flags_anomalies() -> None:
    df = pd.DataFrame(
        {
            "date": [
                "2024-01-02",
                "2024-01-02",  # duplicate
                "2024-01-03",  # OHLC violation (high < close)
                "2024-01-25",  # >10 calendar day gap + extreme jump (+50%)
                "2024-01-26",  # negative price (should be removed)
                "2099-01-01",  # future date (should be removed)
            ],
            "symbol": ["OGDC"] * 6,
            "open": [100.0, 100.0, 101.0, 150.0, -5.0, 100.0],
            "high": [105.0, 105.0, 100.0, 155.0, 10.0, 105.0],
            "low": [98.0, 98.0, 99.0, 148.0, 1.0, 95.0],
            "close": [102.0, 102.5, 103.0, 154.5, 5.0, 101.0],
            "volume": [1000.0, 1100.0, -50.0, 2000.0, 100.0, 100.0],
        }
    )

    cleaned, report = validate_ohlcv(df, reference_date=pd.Timestamp("2026-12-13"))
    assert_ohlcv_valid(cleaned)

    assert report.duplicate_rows_removed == 1
    assert report.future_rows_removed == 1
    assert report.non_positive_price_rows_removed == 1
    assert report.negative_volume_rows_fixed == 1
    assert report.ohlc_violations_repaired == 1
    assert report.extreme_jump_rows_flagged == 1
    assert report.large_gap_events == 1
    assert report.symbols_with_large_gaps == ["OGDC"]
    assert len(cleaned) == 3


def test_merge_index_history_prefers_live_on_overlap() -> None:
    hist = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-01", "2020-01-02"]),
            "symbol": ["KSE100", "KSE100"],
            "open": [40000.0, 40100.0],
            "high": [40200.0, 40300.0],
            "low": [39900.0, 40000.0],
            "close": [40100.0, 40200.0],
            "volume": [100.0, 100.0],
            "source": ["historical_csv", "historical_csv"],
        }
    )
    live = pd.DataFrame(
        {
            "date": pd.to_datetime(["2020-01-02", "2020-01-03"]),
            "symbol": ["KSE100", "KSE100"],
            "open": [40150.0, 40500.0],
            "high": [40400.0, 40600.0],
            "low": [40050.0, 40400.0],
            "close": [40350.0, 40550.0],
            "volume": [200.0, 250.0],
            "source": ["psxdata", "psxdata"],
        }
    )
    merged = merge_index_history(hist, live)
    assert len(merged) == 3
    overlap = merged.loc[merged["date"] == pd.Timestamp("2020-01-02")].iloc[0]
    assert overlap["source"] == "psxdata"
    assert overlap["close"] == pytest.approx(40350.0)


def test_fallback_chain_uses_offline_cache_when_primary_fails(tmp_path: Path) -> None:
    sample = pd.DataFrame(
        {
            "date": pd.to_datetime(["2024-01-02", "2024-01-03"]),
            "open": [100.0, 102.0],
            "high": [103.0, 105.0],
            "low": [99.0, 101.0],
            "close": [102.0, 104.0],
            "volume": [1000.0, 1200.0],
        }
    )
    sample.to_parquet(tmp_path / "history_OGDC.parquet", index=False)

    chain = FallbackChainDataSource([_FailingDataSource(), CachedOnlyDataSource(tmp_path)])
    out = chain.get_stock_history("OGDC", start="2024-01-03")
    assert len(out) == 1
    assert out.iloc[0]["close"] == pytest.approx(104.0)


def test_real_historical_csv_loads_and_validates() -> None:
    cfg = get_settings()
    if not cfg.historical_kse100_csv.exists():
        pytest.skip("Raw historical CSV not present in this environment")
    df = load_historical_kse100_csv(cfg.historical_kse100_csv)
    cleaned, report = validate_ohlcv(df)
    assert_ohlcv_valid(cleaned)
    assert len(cleaned) > 3000
    assert report.date_min is not None and report.date_min.startswith("2008-")


def test_sample_dataset_integrity() -> None:
    cfg = get_settings()
    index_csv = cfg.sample_dir / "kse100_index_sample.csv"
    stocks_csv = cfg.sample_dir / "kse100_stocks_sample.csv"
    constituents_csv = cfg.sample_dir / "constituents_sample.csv"

    assert index_csv.exists(), "Sample index CSV missing"
    assert stocks_csv.exists(), "Sample stocks CSV missing"
    assert constituents_csv.exists(), "Sample constituents CSV missing"

    idx_df = pd.read_csv(index_csv, parse_dates=["date"])
    stk_df = pd.read_csv(stocks_csv, parse_dates=["date"])
    con_df = pd.read_csv(constituents_csv)

    assert_ohlcv_valid(idx_df)
    assert_ohlcv_valid(stk_df)
    assert stk_df["symbol"].nunique() >= 8
    assert len(idx_df) >= 500
    assert len(con_df) == stk_df["symbol"].nunique()


def test_psx_data_reader_parses_html_and_daterange() -> None:
    from datetime import date

    from bs4 import BeautifulSoup

    from src.ingestion.psx_reader import PSXDataReader

    reader = PSXDataReader()
    months = reader.daterange(date(2026, 10, 15), date(2026, 12, 16))
    assert months == [date(2026, 10, 1), date(2026, 11, 1), date(2026, 12, 1)]

    sample_html = (
        "<table><tbody>"
        "<tr><td>Dec 16, 2026</td><td>284.85</td><td>285.98</td>"
        "<td>281.80</td><td>282.56</td><td>2,018,234</td></tr>"
        "</tbody></table>"
    )
    frame = reader.toframe(BeautifulSoup(sample_html, "html.parser"))
    clean = reader.preprocess([frame])
    assert len(clean) == 1
    assert clean.iloc[0]["close"] == pytest.approx(282.56)
    assert clean.iloc[0]["volume"] == pytest.approx(2018234.0)
