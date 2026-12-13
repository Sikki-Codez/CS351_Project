"""Walk-forward weekly cross-sectional long-only backtester vs KSE-100 buy-and-hold."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.engineering import STOCK_FEATURE_COLUMNS, chronological_embargo_split
from src.models.registry import load_latest_model, save_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _perf_stats(weekly_returns: pd.Series) -> dict[str, float]:
    """Compute portfolio statistics from a series of 5-trading-day (weekly) returns."""
    r = weekly_returns.dropna()
    if r.empty:
        return {
            "total_return": 0.0,
            "annualized_return": 0.0,
            "sharpe_ratio": 0.0,
            "max_drawdown": 0.0,
            "hit_rate": 0.0,
        }
    equity = (1.0 + r).cumprod()
    total_ret = float(equity.iloc[-1] - 1.0)
    n_periods = len(r)
    periods_per_year = 252.0 / 5.0
    ann_ret = float((1.0 + total_ret) ** (periods_per_year / max(1, n_periods)) - 1.0)
    vol = float(r.std() * np.sqrt(periods_per_year))
    sharpe = ann_ret / vol if vol > 1e-9 else 0.0
    max_dd = float((equity / equity.cummax() - 1.0).min())
    hit_rate = float((r > 0).mean())
    return {
        "total_return": round(total_ret, 4),
        "annualized_return": round(ann_ret, 4),
        "sharpe_ratio": round(sharpe, 4),
        "max_drawdown": round(max_dd, 4),
        "hit_rate": round(hit_rate, 4),
    }


def run_backtest(
    pooled_df: pd.DataFrame,
    index_df: pd.DataFrame,
    mode: str = "full",
    top_n: int | None = None,
    transaction_cost_bps: float | None = None,
    models_dir: Path | None = None,
    results_csv: Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Run out-of-sample weekly cross-sectional top-N ranker backtest on the test split.

    Disclosures:
    - Survivorship bias: constituent list reflects current KSE-100 membership applied historically.
    - Price returns only: PSX public OHLCV closes exclude cash dividends.
    - Transaction costs: configurable via ALPHAFLOW_TRANSACTION_COST_BPS (default 25 bps).
    """
    cfg = get_settings()
    cost_bps = (
        transaction_cost_bps if transaction_cost_bps is not None else cfg.transaction_cost_bps
    )
    n_hold = top_n if top_n is not None else (10 if mode == "full" else 3)

    reg_artifact, _, _ = load_latest_model("regression", models_dir=models_dir)
    split = chronological_embargo_split(pooled_df, embargo_days=5)
    test_df = split.test.copy()
    test_df["pred_ret_5d"] = reg_artifact["return_model"].predict(test_df[STOCK_FEATURE_COLUMNS])

    # Rebalance every 5 trading days (non-overlapping weekly holding windows)
    test_dates = sorted(test_df["date"].unique())
    rebalance_dates = test_dates[::5]

    idx_s = index_df.sort_values("date").set_index("date")["close"]
    idx_fwd_5d = idx_s.shift(-5) / idx_s - 1.0

    prev_holdings: set[str] = set()
    records: list[dict[str, Any]] = []

    for dt in rebalance_dates:
        day_slice = test_df[test_df["date"] == dt]
        if len(day_slice) < n_hold:
            continue
        top_picks = day_slice.sort_values("pred_ret_5d", ascending=False).head(n_hold)
        curr_holdings = set(top_picks["symbol"].tolist())

        gross_ret = float(top_picks["target_ret_5d"].mean())
        # One-way turnover fraction: fraction of portfolio replaced at rebalance
        turnover = (
            1.0
            if not prev_holdings
            else len(curr_holdings - prev_holdings) / max(1, len(curr_holdings))
        )
        # Round-trip cost on replaced positions (2 * one-way bps * turnover)
        cost_drag = (2.0 * cost_bps / 10_000.0) * turnover
        net_ret = gross_ret - cost_drag

        bm_ret = float(idx_fwd_5d.get(dt, np.nan))
        if np.isnan(bm_ret):
            continue

        records.append(
            {
                "date": pd.Timestamp(dt),
                "gross_return": gross_ret,
                "net_return": net_ret,
                "benchmark_return": bm_ret,
                "turnover": turnover,
                "holdings": sorted(curr_holdings),
            }
        )
        prev_holdings = curr_holdings

    bt_df = pd.DataFrame(records)
    strat_stats = _perf_stats(bt_df["net_return"])
    gross_stats = _perf_stats(bt_df["gross_return"])
    bm_stats = _perf_stats(bt_df["benchmark_return"])
    avg_turnover = round(float(bt_df["turnover"].mean()), 4) if not bt_df.empty else 0.0

    log_experiment(
        task="backtest_weekly_topN",
        model_name="BuyAndHold_KSE100",
        variant="baseline",
        mode=mode,
        primary_metric="sharpe_ratio",
        primary_value=bm_stats["sharpe_ratio"],
        details=bm_stats,
        results_csv=results_csv,
    )
    log_experiment(
        task="backtest_weekly_topN",
        model_name=f"Top{n_hold}_LongOnly_Net({cost_bps}bps)",
        variant="improved",
        mode=mode,
        primary_metric="sharpe_ratio",
        primary_value=strat_stats["sharpe_ratio"],
        details={
            "net": strat_stats,
            "gross": gross_stats,
            "avg_weekly_turnover": avg_turnover,
            "transaction_cost_bps": cost_bps,
        },
        results_csv=results_csv,
    )

    if save_plots and not bt_df.empty:
        fig_dir = cfg.docs_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        bt_df["strat_equity"] = (1.0 + bt_df["net_return"]).cumprod()
        bt_df["bm_equity"] = (1.0 + bt_df["benchmark_return"]).cumprod()

        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.plot(
            bt_df["date"],
            bt_df["strat_equity"],
            label=f"AlphaFlow Top-{n_hold} Net ({cost_bps:.0f} bps)",
            color="#2980b9",
            linewidth=2,
        )
        ax.plot(
            bt_df["date"],
            bt_df["bm_equity"],
            label="KSE-100 Buy & Hold (Price-Only)",
            color="#7f8c8d",
            linestyle="--",
            linewidth=1.6,
        )
        ax.set_title(f"Out-of-Sample Walk-Forward Backtest ({mode} mode) — Price Return Only")
        ax.set_ylabel("Growth of 1.0 PKR")
        ax.set_xlabel("Rebalance Date")
        ax.legend()
        plt.tight_layout()
        fig.savefig(fig_dir / "backtest_equity_curve.png", dpi=150)
        plt.close(fig)

    summary = {
        "mode": mode,
        "top_n": n_hold,
        "rebalance_weeks": len(bt_df),
        "test_period": [
            bt_df["date"].min().strftime("%Y-%m-%d") if not bt_df.empty else None,
            bt_df["date"].max().strftime("%Y-%m-%d") if not bt_df.empty else None,
        ],
        "transaction_cost_bps": cost_bps,
        "avg_weekly_turnover": avg_turnover,
        "strategy_net": strat_stats,
        "strategy_gross": gross_stats,
        "benchmark_kse100": bm_stats,
        "disclosures": [
            "Survivorship bias: uses current KSE-100 constituents applied historically.",
            "Price returns only: cash dividends are excluded.",
            "Decision-support academic simulation, not financial advice.",
        ],
    }
    save_model_artifact(
        "backtest",
        {"summary": summary, "history": bt_df.to_dict(orient="records")},
        metrics={"strategy_net": strat_stats, "benchmark_kse100": bm_stats},
        metadata={"mode": mode, "top_n": n_hold, "transaction_cost_bps": cost_bps},
        models_dir=models_dir,
    )
    return summary
