"""Strictly causal feature engineering and chronological embargo splits for AlphaFlow."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.config import Settings, get_settings
from src.ingestion.validation import filter_liquid_universe

STOCK_FEATURE_COLUMNS = [
    "ret_1d",
    "ret_2d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "close_to_sma5",
    "close_to_sma20",
    "close_to_sma50",
    "sma5_to_sma20",
    "vol_5d",
    "vol_20d",
    "vol_ratio_5_20",
    "rsi_14",
    "hl_range_pct",
    "oc_return",
    "log_volume",
    "vol_zscore_20d",
    "mkt_ret_1d",
    "mkt_ret_5d",
    "mkt_ret_20d",
    "mkt_vol_20d",
    "rel_ret_5d",
    "day_of_week",
    "month",
    "sector_code",
]

INDEX_FEATURE_COLUMNS = [
    "ret_1d",
    "ret_2d",
    "ret_3d",
    "ret_5d",
    "ret_10d",
    "ret_20d",
    "vol_5d",
    "vol_20d",
    "close_to_sma5",
    "close_to_sma20",
    "close_to_sma50",
    "rsi_14",
    "hl_range_pct",
    "day_of_week",
]


@dataclass(frozen=True)
class EmbargoSplit:
    """Chronological train/val/test split with explicit trading-day embargo gaps."""

    train: pd.DataFrame
    val: pd.DataFrame
    test: pd.DataFrame
    embargo_days: int
    train_dates: tuple[str, str]
    val_dates: tuple[str, str]
    test_dates: tuple[str, str]


def load_datasets(
    mode: str = "full",
    settings: Settings | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load index, stocks, and constituents DataFrames for 'full' or 'sample' mode."""
    cfg = settings or get_settings()
    if mode == "sample":
        index_df = pd.read_csv(cfg.sample_dir / "kse100_index_sample.csv", parse_dates=["date"])
        stocks_df = pd.read_csv(cfg.sample_dir / "kse100_stocks_sample.csv", parse_dates=["date"])
        constituents_df = pd.read_csv(cfg.sample_dir / "constituents_sample.csv")
    elif mode == "full":
        index_df = pd.read_parquet(cfg.processed_dir / "kse100_index.parquet")
        stocks_df = pd.read_parquet(cfg.processed_dir / "kse100_stocks.parquet")
        constituents_df = pd.read_csv(cfg.processed_dir / "constituents.csv")
        index_df["date"] = pd.to_datetime(index_df["date"])
        stocks_df["date"] = pd.to_datetime(stocks_df["date"])
    else:
        raise ValueError(f"Unsupported mode '{mode}'; expected 'full' or 'sample'")

    return index_df, stocks_df, constituents_df


def _compute_rsi(close: pd.Series, window: int = 14) -> pd.Series:
    """Strictly causal Relative Strength Index (0–100)."""
    delta = close.diff()
    gain = delta.clip(lower=0.0).rolling(window, min_periods=window).mean()
    loss = (-delta.clip(upper=0.0)).rolling(window, min_periods=window).mean()
    rs = gain / loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


def build_index_features(index_df: pd.DataFrame, horizon: int = 1) -> pd.DataFrame:
    """Build strictly causal lag/rolling features and forward return target for KSE-100 index."""
    df = index_df.sort_values("date").reset_index(drop=True).copy()
    close = df["close"].astype(float)
    df["ret_1d"] = close.pct_change(1)
    df["ret_2d"] = close.pct_change(2)
    df["ret_3d"] = close.pct_change(3)
    df["ret_5d"] = close.pct_change(5)
    df["ret_10d"] = close.pct_change(10)
    df["ret_20d"] = close.pct_change(20)

    df["vol_5d"] = df["ret_1d"].rolling(5).std() * np.sqrt(252.0)
    df["vol_20d"] = df["ret_1d"].rolling(20).std() * np.sqrt(252.0)

    sma5 = close.rolling(5).mean()
    sma20 = close.rolling(20).mean()
    sma50 = close.rolling(50).mean()
    df["close_to_sma5"] = close / sma5 - 1.0
    df["close_to_sma20"] = close / sma20 - 1.0
    df["close_to_sma50"] = close / sma50 - 1.0
    df["rsi_14"] = _compute_rsi(close, 14)
    df["hl_range_pct"] = (df["high"] - df["low"]) / close
    df["day_of_week"] = df["date"].dt.dayofweek.astype(float)

    # Forward target (next `horizon` trading days)
    df["target_ret"] = close.shift(-horizon) / close - 1.0
    df["target_close"] = close.shift(-horizon)

    if "is_extreme_jump" in df.columns:
        jump = df["is_extreme_jump"].astype(bool)
        bad_past = jump.rolling(20, min_periods=1).max().astype(bool)
        bad_future = (
            jump.shift(-horizon).rolling(horizon, min_periods=1).max().fillna(0).astype(bool)
        )
        df = df.loc[~(bad_past | bad_future)].copy()

    cols_needed = INDEX_FEATURE_COLUMNS + ["target_ret", "target_close"]
    df = df.dropna(subset=cols_needed).reset_index(drop=True)
    return df


def build_stock_features(
    stocks_df: pd.DataFrame,
    index_df: pd.DataFrame,
    horizon: int = 5,
    mode: str = "full",
    drop_missing_targets: bool = True,
    skip_liquidity_filter: bool = False,
) -> tuple[pd.DataFrame, dict[str, object]]:
    """Build pooled strictly causal features and next-5-day targets across liquid KSE-100 stocks.

    Excludes any row whose trailing 20-day feature window or forward `horizon`-day label
    crosses a flagged extreme jump / corporate action, and excludes low-liquidity days.
    """
    if skip_liquidity_filter:
        liquid_df = stocks_df.copy()
        liq_summary: dict[str, object] = {
            "total_symbols_in": int(stocks_df["symbol"].nunique()),
            "liquid_symbols_out": int(stocks_df["symbol"].nunique()),
            "skipped": True,
        }
    else:
        min_days = 500 if mode == "full" else 250
        min_mean_vol = 50_000.0 if mode == "full" else 10_000.0
        liquid_df, liq_summary = filter_liquid_universe(
            stocks_df, min_days=min_days, min_mean_volume=min_mean_vol
        )

    # Strictly causal market context features from KSE-100 index
    mkt = index_df.sort_values("date").copy()
    mkt["mkt_ret_1d"] = mkt["close"].pct_change(1)
    mkt["mkt_ret_5d"] = mkt["close"].pct_change(5)
    mkt["mkt_ret_20d"] = mkt["close"].pct_change(20)
    mkt["mkt_vol_20d"] = mkt["mkt_ret_1d"].rolling(20).std() * np.sqrt(252.0)
    mkt_ctx = mkt[["date", "mkt_ret_1d", "mkt_ret_5d", "mkt_ret_20d", "mkt_vol_20d"]]

    # Deterministic sector encoding
    sectors = sorted(
        liquid_df.get("sector_name", pd.Series(["UNKNOWN"])).fillna("UNKNOWN").unique()
    )
    sector_to_code = {s: float(i) for i, s in enumerate(sectors)}

    frames: list[pd.DataFrame] = []
    for _sym, grp in liquid_df.sort_values(["symbol", "date"]).groupby("symbol", sort=False):
        g = grp.reset_index(drop=True).copy()
        close = g["close"].astype(float)
        vol = g["volume"].astype(float)

        g["ret_1d"] = close.pct_change(1)
        g["ret_2d"] = close.pct_change(2)
        g["ret_3d"] = close.pct_change(3)
        g["ret_5d"] = close.pct_change(5)
        g["ret_10d"] = close.pct_change(10)
        g["ret_20d"] = close.pct_change(20)
        # Strictly causal trailing 12-month return (used only for backtest momentum benchmark)
        g["ret_252d"] = close / close.shift(252) - 1.0

        sma5 = close.rolling(5).mean()
        sma20 = close.rolling(20).mean()
        sma50 = close.rolling(50).mean()
        g["close_to_sma5"] = close / sma5 - 1.0
        g["close_to_sma20"] = close / sma20 - 1.0
        g["close_to_sma50"] = close / sma50 - 1.0
        g["sma5_to_sma20"] = sma5 / sma20 - 1.0

        g["vol_5d"] = g["ret_1d"].rolling(5).std() * np.sqrt(252.0)
        g["vol_20d"] = g["ret_1d"].rolling(20).std() * np.sqrt(252.0)
        g["vol_ratio_5_20"] = g["vol_5d"] / g["vol_20d"].replace(0.0, np.nan)

        g["rsi_14"] = _compute_rsi(close, 14)
        g["hl_range_pct"] = (g["high"] - g["low"]) / close
        g["oc_return"] = (close - g["open"]) / g["open"]

        log_vol = np.log1p(vol.clip(lower=0.0))
        g["log_volume"] = log_vol
        vol_std = log_vol.rolling(20).std().replace(0.0, np.nan)
        g["vol_zscore_20d"] = (log_vol - log_vol.rolling(20).mean()) / vol_std

        g["day_of_week"] = g["date"].dt.dayofweek.astype(float)
        g["month"] = g["date"].dt.month.astype(float)
        g["sector_name"] = g.get("sector_name", "UNKNOWN")
        g["sector_code"] = g["sector_name"].fillna("UNKNOWN").map(sector_to_code).fillna(0.0)

        # Forward targets over next `horizon` trading days
        g["target_ret_5d"] = close.shift(-horizon) / close - 1.0
        g["target_up_5d"] = (g["target_ret_5d"] > 0.0).astype(int)
        # Forward realized annualized volatility over days t+1..t+horizon
        fwd_vol = g["ret_1d"].shift(-1).rolling(horizon).std().shift(-(horizon - 1)) * np.sqrt(
            252.0
        )
        g["target_vol_5d"] = fwd_vol

        # Exclude rows whose 20d feature window or forward horizon crosses a corporate action/jump
        if "is_extreme_jump" in g.columns:
            jump = g["is_extreme_jump"].astype(bool)
            bad_past = jump.rolling(20, min_periods=1).max().astype(bool)
            if drop_missing_targets:
                # Check if any of t+1 .. t+horizon is an extreme jump
                bad_future = pd.Series(False, index=g.index)
                for step in range(1, horizon + 1):
                    bad_future = bad_future | jump.shift(-step, fill_value=False).astype(bool)
                g["exclude_corporate_action_window"] = bad_past | bad_future
            else:
                g["exclude_corporate_action_window"] = bad_past
        else:
            g["exclude_corporate_action_window"] = False

        if "is_low_liquidity_day" not in g.columns:
            g["is_low_liquidity_day"] = g["volume"] < 1_000.0

        frames.append(g)

    pooled = pd.concat(frames, ignore_index=True)
    pooled = pooled.merge(mkt_ctx, on="date", how="left")
    pooled["rel_ret_5d"] = pooled["ret_5d"] - pooled["mkt_ret_5d"]

    rows_before_exclusions = len(pooled)
    pooled = pooled.loc[
        (~pooled["exclude_corporate_action_window"]) & (~pooled["is_low_liquidity_day"])
    ].copy()
    rows_excluded_ca_liq = rows_before_exclusions - len(pooled)

    needed = (
        STOCK_FEATURE_COLUMNS + ["target_ret_5d", "target_up_5d", "target_vol_5d"]
        if drop_missing_targets
        else STOCK_FEATURE_COLUMNS
    )
    pooled = pooled.replace([np.inf, -np.inf], np.nan).dropna(subset=needed)
    pooled = pooled.sort_values(["date", "symbol"]).reset_index(drop=True)

    meta: dict[str, object] = {
        "liquidity_filter": liq_summary,
        "sector_to_code": sector_to_code,
        "horizon_days": horizon,
        "rows_excluded_corporate_action_or_low_liquidity": int(rows_excluded_ca_liq),
        "final_feature_rows": int(len(pooled)),
        "final_symbols": int(pooled["symbol"].nunique()),
    }
    return pooled, meta


def chronological_embargo_split(
    df: pd.DataFrame,
    date_col: str = "date",
    train_frac: float = 0.70,
    val_frac: float = 0.15,
    embargo_days: int = 5,
) -> EmbargoSplit:
    """Split a time-ordered panel chronologically with >= `embargo_days` gap between sets.

    Leaving an embargo gap equal to the label horizon (5 trading days) prevents any
    overlapping forward-return labels from leaking across train/validation/test boundaries.
    """
    unique_dates = np.sort(pd.to_datetime(df[date_col]).unique())
    n_dates = len(unique_dates)
    if n_dates < 3 * embargo_days + 30:
        raise ValueError(f"Not enough unique trading dates ({n_dates}) for embargo={embargo_days}")

    train_end_idx = int(n_dates * train_frac)
    val_start_idx = train_end_idx + embargo_days
    val_end_idx = val_start_idx + int(n_dates * val_frac)
    test_start_idx = val_end_idx + embargo_days

    if test_start_idx >= n_dates - 5:
        raise ValueError("Embargo split left too few test dates")

    train_dates = set(unique_dates[:train_end_idx])
    val_dates = set(unique_dates[val_start_idx:val_end_idx])
    test_dates = set(unique_dates[test_start_idx:])

    dcol = pd.to_datetime(df[date_col])
    train_df = df.loc[dcol.isin(train_dates)].copy().reset_index(drop=True)
    val_df = df.loc[dcol.isin(val_dates)].copy().reset_index(drop=True)
    test_df = df.loc[dcol.isin(test_dates)].copy().reset_index(drop=True)

    return EmbargoSplit(
        train=train_df,
        val=val_df,
        test=test_df,
        embargo_days=embargo_days,
        train_dates=(
            pd.Timestamp(unique_dates[0]).strftime("%Y-%m-%d"),
            pd.Timestamp(unique_dates[train_end_idx - 1]).strftime("%Y-%m-%d"),
        ),
        val_dates=(
            pd.Timestamp(unique_dates[val_start_idx]).strftime("%Y-%m-%d"),
            pd.Timestamp(unique_dates[val_end_idx - 1]).strftime("%Y-%m-%d"),
        ),
        test_dates=(
            pd.Timestamp(unique_dates[test_start_idx]).strftime("%Y-%m-%d"),
            pd.Timestamp(unique_dates[-1]).strftime("%Y-%m-%d"),
        ),
    )
