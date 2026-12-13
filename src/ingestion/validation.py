"""Validation and anomaly detection for daily OHLCV market datasets."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

CANONICAL_COLUMNS = ["date", "symbol", "open", "high", "low", "close", "volume"]


@dataclass
class ValidationReport:
    """Summary of data-quality checks performed on an OHLCV dataset."""

    total_rows_in: int = 0
    total_rows_out: int = 0
    symbols_count: int = 0
    date_min: str | None = None
    date_max: str | None = None
    duplicate_rows_removed: int = 0
    future_rows_removed: int = 0
    non_positive_price_rows_removed: int = 0
    negative_volume_rows_fixed: int = 0
    ohlc_violations_repaired: int = 0
    extreme_jump_rows_flagged: int = 0
    corporate_action_rows_flagged: int = 0
    low_liquidity_rows_flagged: int = 0
    large_gap_events: int = 0
    symbols_with_large_gaps: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def validate_ohlcv(
    df: pd.DataFrame,
    extreme_jump_threshold: float = 0.35,
    max_calendar_gap_days: int = 10,
    reference_date: pd.Timestamp | None = None,
) -> tuple[pd.DataFrame, ValidationReport]:
    """Validate, clean, and flag anomalies in a daily OHLCV DataFrame.

    Parameters
    ----------
    df:
        Input DataFrame containing at least `date`, `symbol`, `open`, `high`,
        `low`, `close`, `volume`.
    extreme_jump_threshold:
        Absolute single-day return threshold (default 0.35 = 35%) above which
        a row is flagged with `is_extreme_jump = True` (e.g., unadjusted splits).
    max_calendar_gap_days:
        Calendar-day gap between consecutive trading days considered a large gap.
    reference_date:
        Upper bound for valid dates (defaults to today's date).
    """
    missing = set(CANONICAL_COLUMNS) - set(df.columns)
    if missing:
        raise ValueError(f"OHLCV DataFrame missing required columns: {sorted(missing)}")

    report = ValidationReport(total_rows_in=len(df))
    if df.empty:
        out = df.copy()
        out["is_ohlc_repaired"] = pd.Series(dtype=bool)
        out["is_extreme_jump"] = pd.Series(dtype=bool)
        return out, report

    work = df.copy()
    work["date"] = pd.to_datetime(work["date"], errors="coerce").dt.normalize()
    work["symbol"] = work["symbol"].astype(str).str.upper().str.strip()
    for col in ("open", "high", "low", "close", "volume"):
        work[col] = pd.to_numeric(work[col], errors="coerce").astype("float64")

    work = work.dropna(subset=["date", "symbol", "open", "high", "low", "close"])

    # 1. Remove future dates
    cutoff = (reference_date or pd.Timestamp.today()).normalize()
    future_mask = work["date"] > cutoff
    report.future_rows_removed = int(future_mask.sum())
    work = work.loc[~future_mask].copy()

    # 2. Remove non-positive prices
    bad_price_mask = (
        (work["open"] <= 0) | (work["high"] <= 0) | (work["low"] <= 0) | (work["close"] <= 0)
    )
    report.non_positive_price_rows_removed = int(bad_price_mask.sum())
    work = work.loc[~bad_price_mask].copy()

    # 3. Fix negative or missing volumes
    work["volume"] = work["volume"].fillna(0.0)
    neg_vol_mask = work["volume"] < 0
    report.negative_volume_rows_fixed = int(neg_vol_mask.sum())
    work.loc[neg_vol_mask, "volume"] = 0.0

    # 4. Sort chronologically and deduplicate (symbol, date)
    work = work.sort_values(["symbol", "date"], kind="mergesort")
    before_dedup = len(work)
    work = work.drop_duplicates(subset=["symbol", "date"], keep="last").reset_index(drop=True)
    report.duplicate_rows_removed = before_dedup - len(work)

    # 5. Repair OHLC invariants: high >= max(O,C,L) and low <= min(O,C,H)
    row_max = work[["open", "high", "low", "close"]].max(axis=1)
    row_min = work[["open", "high", "low", "close"]].min(axis=1)
    ohlc_bad = (work["high"] < row_max) | (work["low"] > row_min) | (work["high"] < work["low"])
    report.ohlc_violations_repaired = int(ohlc_bad.sum())
    work["is_ohlc_repaired"] = ohlc_bad
    if ohlc_bad.any():
        work.loc[ohlc_bad, "high"] = row_max.loc[ohlc_bad]
        work.loc[ohlc_bad, "low"] = row_min.loc[ohlc_bad]

    # 6. Flag extreme single-day jumps and likely corporate actions (splits / bonus / consolidation)
    prev_close = work.groupby("symbol")["close"].shift(1)
    pct_ret = work["close"] / prev_close - 1.0
    extreme_mask = pct_ret.abs() > extreme_jump_threshold
    work["is_extreme_jump"] = extreme_mask.fillna(False)
    work["is_corporate_action"] = (work["is_extreme_jump"] & (prev_close >= 5.0)).fillna(False)
    work["is_low_liquidity_day"] = work["volume"] < 1_000.0
    report.extreme_jump_rows_flagged = int(work["is_extreme_jump"].sum())
    report.corporate_action_rows_flagged = int(work["is_corporate_action"].sum())
    report.low_liquidity_rows_flagged = int(work["is_low_liquidity_day"].sum())

    # 7. Detect large calendar gaps per symbol
    gap_days = work.groupby("symbol")["date"].diff().dt.days
    gap_mask = gap_days > max_calendar_gap_days
    report.large_gap_events = int(gap_mask.sum())
    report.symbols_with_large_gaps = sorted(work.loc[gap_mask, "symbol"].unique().tolist())

    report.total_rows_out = len(work)
    report.symbols_count = int(work["symbol"].nunique())
    if not work.empty:
        report.date_min = work["date"].min().strftime("%Y-%m-%d")
        report.date_max = work["date"].max().strftime("%Y-%m-%d")

    return work, report


def assert_ohlcv_valid(df: pd.DataFrame) -> None:
    """Strict post-validation assertions used by pipeline checks and unit tests."""
    assert not df.empty, "OHLCV DataFrame must not be empty"
    assert not df.duplicated(subset=["symbol", "date"]).any(), "Duplicate (symbol, date) rows exist"
    assert (df[["open", "high", "low", "close"]] > 0).all().all(), "Non-positive prices exist"
    assert (df["volume"] >= 0).all(), "Negative volumes exist"
    assert (df["high"] >= df[["open", "close", "low"]].max(axis=1) - 1e-9).all(), "High < O/C/L"
    assert (df["low"] <= df[["open", "close", "high"]].min(axis=1) + 1e-9).all(), "Low > O/C/H"
    assert np.isfinite(
        df[["open", "high", "low", "close", "volume"]].to_numpy(dtype=float)
    ).all(), "Non-finite values in OHLCV"


def filter_liquid_universe(
    stocks_df: pd.DataFrame,
    min_days: int = 500,
    min_mean_volume: float = 50_000.0,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Filter stocks to those meeting minimum history and average daily volume rules.

    Returns the filtered DataFrame and a summary dictionary of included/excluded tickers.
    """
    stats = stocks_df.groupby("symbol").agg(
        n_days=("date", "count"),
        mean_volume=("volume", "mean"),
    )
    passing_mask = (stats["n_days"] >= min_days) & (stats["mean_volume"] >= min_mean_volume)
    included = sorted(stats.index[passing_mask].tolist())
    excluded = sorted(stats.index[~passing_mask].tolist())
    filtered = stocks_df.loc[stocks_df["symbol"].isin(included)].copy().reset_index(drop=True)
    summary: dict[str, object] = {
        "min_days": min_days,
        "min_mean_volume": min_mean_volume,
        "total_symbols": int(len(stats)),
        "passed_symbols": len(included),
        "excluded_symbols": excluded,
    }
    return filtered, summary
