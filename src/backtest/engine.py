"""Walk-forward weekly cross-sectional long-only backtester vs KSE-100 buy-and-hold."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.engineering import STOCK_FEATURE_COLUMNS, chronological_embargo_split
from src.models.registry import load_latest_model, save_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _perf_stats(period_returns: pd.Series, step_days: int = 5) -> dict[str, float]:
    """Compute portfolio statistics from non-overlapping `step_days` period returns."""
    r = period_returns.dropna()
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
    periods_per_year = 252.0 / float(step_days)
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


def _simulate_strategy(
    test_df: pd.DataFrame,
    idx_fwd_5d: pd.Series,
    n_hold: int,
    cost_bps: float,
    rebalance_weeks: int = 1,
) -> tuple[pd.DataFrame, dict[str, float], dict[str, float], float]:
    """Simulate a long-only top-N ranker rebalanced every `rebalance_weeks` (5-day steps)."""
    test_dates = sorted(test_df["date"].unique())
    weekly_dates = test_dates[::5]

    prev_holdings: set[str] = set()
    active_holdings: list[str] = []
    records: list[dict[str, Any]] = []

    for week_idx, dt in enumerate(weekly_dates):
        day_slice = test_df[test_df["date"] == dt]
        if len(day_slice) < n_hold:
            continue

        rebalance_now = (week_idx % rebalance_weeks == 0) or (not active_holdings)
        if rebalance_now:
            top_picks = day_slice.sort_values("pred_ret_5d", ascending=False).head(n_hold)
            active_holdings = top_picks["symbol"].tolist()
        else:
            # Hold previous picks that are still tradable today; fill any drop-outs by rank
            avail = day_slice.set_index("symbol")
            kept = [s for s in active_holdings if s in avail.index]
            if len(kept) < n_hold:
                extras = (
                    day_slice[~day_slice["symbol"].isin(kept)]
                    .sort_values("pred_ret_5d", ascending=False)
                    .head(n_hold - len(kept))["symbol"]
                    .tolist()
                )
                kept.extend(extras)
            active_holdings = kept[:n_hold]

        held_slice = day_slice[day_slice["symbol"].isin(active_holdings)]
        curr_set = set(held_slice["symbol"].tolist())
        gross_ret = float(held_slice["target_ret_5d"].mean())
        turnover = (
            1.0 if not prev_holdings else len(curr_set - prev_holdings) / max(1, len(curr_set))
        )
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
                "holdings": sorted(curr_set),
            }
        )
        prev_holdings = curr_set

    bt_df = pd.DataFrame(records)
    if bt_df.empty:
        empty = _perf_stats(pd.Series(dtype=float))
        return bt_df, empty, empty, 0.0
    net_stats = _perf_stats(bt_df["net_return"], step_days=5)
    gross_stats = _perf_stats(bt_df["gross_return"], step_days=5)
    avg_turnover = round(float(bt_df["turnover"].mean()), 4)
    return bt_df, net_stats, gross_stats, avg_turnover


def _compute_weekly_ic(test_df: pd.DataFrame) -> dict[str, float]:
    """Compute weekly cross-sectional Spearman Information Coefficient (mean, std, t-stat)."""
    test_dates = sorted(test_df["date"].unique())[::5]
    ics: list[float] = []
    for dt in test_dates:
        s = test_df[test_df["date"] == dt]
        if len(s) < 5:
            continue
        corr, _ = spearmanr(s["pred_ret_5d"], s["target_ret_5d"])
        if np.isfinite(corr):
            ics.append(float(corr))
    if not ics:
        return {"mean_ic": 0.0, "std_ic": 0.0, "t_stat": 0.0, "n_weeks": 0}
    arr = np.asarray(ics, dtype=float)
    mean_ic = float(arr.mean())
    std_ic = float(arr.std(ddof=1)) if len(arr) > 1 else 0.0
    t_stat = mean_ic / (std_ic / np.sqrt(len(arr))) if std_ic > 1e-12 else 0.0
    return {
        "mean_ic": round(mean_ic, 4),
        "std_ic": round(std_ic, 4),
        "t_stat": round(float(t_stat), 4),
        "n_weeks": int(len(arr)),
    }


def _simulate_rule_benchmark(
    test_df: pd.DataFrame,
    valid_dates: list[pd.Timestamp],
    score_col: str | None,
    ascending: bool,
    n_hold: int | None,
    cost_bps: float,
) -> dict[str, Any]:
    """Simulate a weekly simple rule benchmark (equal-weight, momentum, or low-vol)."""
    prev_set: set[str] = set()
    net_rets: list[float] = []
    turnovers: list[float] = []

    for dt in valid_dates:
        s = test_df[test_df["date"] == dt]
        if score_col is not None:
            s = s.dropna(subset=[score_col])
            if n_hold is not None and len(s) < n_hold:
                continue
            picks = s.sort_values(score_col, ascending=ascending)
            if n_hold is not None:
                picks = picks.head(n_hold)
        else:
            picks = s
        if picks.empty:
            continue
        curr_set = set(picks["symbol"].tolist())
        gross = float(picks["target_ret_5d"].mean())
        turnover = 1.0 if not prev_set else len(curr_set - prev_set) / max(1, len(curr_set))
        net_rets.append(gross - (2.0 * cost_bps / 10_000.0) * turnover)
        turnovers.append(turnover)
        prev_set = curr_set

    stats = _perf_stats(pd.Series(net_rets, dtype=float), step_days=5)
    stats["avg_weekly_turnover"] = round(float(np.mean(turnovers)), 4) if turnovers else 0.0
    return stats


def _turnover_matched_random_baseline(
    test_df: pd.DataFrame,
    valid_dates: list[pd.Timestamp],
    n_hold: int,
    cost_bps: float,
    target_turnover: float,
    model_net_return: float,
    model_net_sharpe: float,
    n_trials: int = 500,
) -> dict[str, Any]:
    """Simulate random top-N portfolios whose weekly replacement rate matches `target_turnover`."""
    rng = np.random.default_rng(123)
    by_date: list[tuple[np.ndarray, dict[str, float]]] = []
    for dt in valid_dates:
        s = test_df[test_df["date"] == dt]
        if len(s) >= n_hold:
            syms = s["symbol"].to_numpy()
            ret_map = dict(zip(syms, s["target_ret_5d"].to_numpy(dtype=float), strict=True))
            by_date.append((syms, ret_map))

    if not by_date:
        return {"n_trials": 0}

    n_replace = max(1, min(n_hold, int(round(target_turnover * n_hold))))
    rand_returns = np.empty(n_trials, dtype=float)
    rand_sharpes = np.empty(n_trials, dtype=float)
    rand_turnovers = np.empty(n_trials, dtype=float)
    periods_per_year = 252.0 / 5.0

    for t in range(n_trials):
        held: list[str] = []
        wk_rets = np.empty(len(by_date), dtype=float)
        wk_tos = np.empty(len(by_date), dtype=float)
        for i, (syms, ret_map) in enumerate(by_date):
            sym_set = set(syms.tolist())
            if not held:
                chosen = rng.choice(syms, size=n_hold, replace=False).tolist()
                to = 1.0
            else:
                avail_held = [h for h in held if h in sym_set]
                n_keep = max(0, min(len(avail_held), n_hold - n_replace))
                kept = (
                    rng.choice(avail_held, size=n_keep, replace=False).tolist()
                    if n_keep > 0
                    else []
                )
                pool = [s for s in syms if s not in kept]
                need = n_hold - len(kept)
                added = rng.choice(pool, size=need, replace=False).tolist() if need > 0 else []
                chosen = kept + added
                to = len(set(chosen) - set(held)) / float(n_hold)
            gross = float(np.mean([ret_map[c] for c in chosen]))
            wk_rets[i] = gross - (2.0 * cost_bps / 10_000.0) * to
            wk_tos[i] = to
            held = chosen

        eq = float(np.prod(1.0 + wk_rets) - 1.0)
        ann = (1.0 + eq) ** (periods_per_year / len(wk_rets)) - 1.0
        vol = float(np.std(wk_rets, ddof=1) * np.sqrt(periods_per_year))
        rand_returns[t] = eq
        rand_sharpes[t] = ann / vol if vol > 1e-9 else 0.0
        rand_turnovers[t] = float(wk_tos.mean())

    return {
        "n_trials": n_trials,
        "target_turnover": round(target_turnover, 4),
        "achieved_turnover_mean": round(float(rand_turnovers.mean()), 4),
        "random_net_return_mean": round(float(rand_returns.mean()), 4),
        "random_net_return_std": round(float(rand_returns.std()), 4),
        "random_net_sharpe_mean": round(float(rand_sharpes.mean()), 4),
        "model_net_return_percentile": round(
            float((rand_returns <= model_net_return).mean() * 100), 1
        ),
        "model_net_sharpe_percentile": round(
            float((rand_sharpes <= model_net_sharpe).mean() * 100), 1
        ),
    }


def _monte_carlo_random_baseline(
    test_df: pd.DataFrame,
    valid_dates: list[pd.Timestamp],
    n_hold: int,
    cost_bps: float,
    model_net_return: float,
    model_net_sharpe: float,
    n_trials: int = 500,
) -> dict[str, Any]:
    """Simulate `n_trials` random weekly top-N portfolios with identical costs & rebalancing."""
    rng = np.random.default_rng(42)
    by_date: list[tuple[np.ndarray, np.ndarray]] = []
    for dt in valid_dates:
        s = test_df[test_df["date"] == dt]
        if len(s) >= n_hold:
            by_date.append((s["symbol"].to_numpy(), s["target_ret_5d"].to_numpy(dtype=float)))

    if not by_date:
        return {"n_trials": 0}

    rand_returns = np.empty(n_trials, dtype=float)
    rand_sharpes = np.empty(n_trials, dtype=float)
    periods_per_year = 252.0 / 5.0

    for t in range(n_trials):
        prev_set: set[str] = set()
        wk_rets = np.empty(len(by_date), dtype=float)
        for i, (syms, rets) in enumerate(by_date):
            idx = rng.choice(len(syms), size=n_hold, replace=False)
            curr_set = set(syms[idx].tolist())
            gross = float(rets[idx].mean())
            turnover = 1.0 if not prev_set else len(curr_set - prev_set) / float(n_hold)
            wk_rets[i] = gross - (2.0 * cost_bps / 10_000.0) * turnover
            prev_set = curr_set
        eq = float(np.prod(1.0 + wk_rets) - 1.0)
        ann = (1.0 + eq) ** (periods_per_year / len(wk_rets)) - 1.0
        vol = float(np.std(wk_rets, ddof=1) * np.sqrt(periods_per_year))
        rand_returns[t] = eq
        rand_sharpes[t] = ann / vol if vol > 1e-9 else 0.0

    return {
        "n_trials": n_trials,
        "random_net_return_mean": round(float(rand_returns.mean()), 4),
        "random_net_return_std": round(float(rand_returns.std()), 4),
        "random_net_return_p50": round(float(np.percentile(rand_returns, 50)), 4),
        "random_net_sharpe_mean": round(float(rand_sharpes.mean()), 4),
        "random_net_sharpe_p50": round(float(np.percentile(rand_sharpes, 50)), 4),
        "model_net_return_percentile": round(
            float((rand_returns <= model_net_return).mean() * 100), 1
        ),
        "model_net_sharpe_percentile": round(
            float((rand_sharpes <= model_net_sharpe).mean() * 100), 1
        ),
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

    idx_s = index_df.sort_values("date").set_index("date")["close"]
    idx_fwd_5d = idx_s.shift(-5) / idx_s - 1.0

    bt_df, strat_stats, gross_stats, avg_turnover = _simulate_strategy(
        test_df, idx_fwd_5d, n_hold=n_hold, cost_bps=cost_bps, rebalance_weeks=1
    )
    bm_stats = _perf_stats(bt_df["benchmark_return"], step_days=5)
    ic_stats = _compute_weekly_ic(test_df)

    n_mc = 500 if mode == "full" else 50
    valid_dates = bt_df["date"].tolist()
    mc_stats = _monte_carlo_random_baseline(
        test_df=test_df,
        valid_dates=valid_dates,
        n_hold=n_hold,
        cost_bps=cost_bps,
        model_net_return=strat_stats["total_return"],
        model_net_sharpe=strat_stats["sharpe_ratio"],
        n_trials=n_mc,
    )
    tm_mc_stats = _turnover_matched_random_baseline(
        test_df=test_df,
        valid_dates=valid_dates,
        n_hold=n_hold,
        cost_bps=cost_bps,
        target_turnover=avg_turnover,
        model_net_return=strat_stats["total_return"],
        model_net_sharpe=strat_stats["sharpe_ratio"],
        n_trials=n_mc,
    )
    simple_benchmarks = {
        "equal_weight_all_liquid": _simulate_rule_benchmark(
            test_df, valid_dates, score_col=None, ascending=False, n_hold=None, cost_bps=cost_bps
        ),
        "momentum_12m_topN": _simulate_rule_benchmark(
            test_df,
            valid_dates,
            score_col="ret_252d" if "ret_252d" in test_df.columns else "ret_20d",
            ascending=False,
            n_hold=n_hold,
            cost_bps=cost_bps,
        ),
        "low_volatility_topN": _simulate_rule_benchmark(
            test_df,
            valid_dates,
            score_col="vol_20d",
            ascending=True,
            n_hold=n_hold,
            cost_bps=cost_bps,
        ),
        "turnover_matched_random": tm_mc_stats,
    }

    # Sensitivity grid: costs (0/25/50/100 bps) x rebalance (1/2/4 wks) x top-N (5/10/20)
    sensitivity: list[dict[str, Any]] = []
    if mode == "full":
        for c_bps in (0.0, 25.0, 50.0, 100.0):
            for reb_w in (1, 2, 4):
                for top_k in (5, 10, 20):
                    _, s_net, _, s_to = _simulate_strategy(
                        test_df, idx_fwd_5d, n_hold=top_k, cost_bps=c_bps, rebalance_weeks=reb_w
                    )
                    sensitivity.append(
                        {
                            "cost_bps": int(c_bps),
                            "rebalance_weeks": reb_w,
                            "top_n": top_k,
                            "net_return": s_net["total_return"],
                            "sharpe": s_net["sharpe_ratio"],
                            "max_drawdown": s_net["max_drawdown"],
                            "avg_turnover": s_to,
                        }
                    )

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
        model_name=f"RandomTop{n_hold}_MC{n_mc}({cost_bps}bps)",
        variant="baseline",
        mode=mode,
        primary_metric="sharpe_ratio",
        primary_value=mc_stats.get("random_net_sharpe_mean", 0.0),
        details=mc_stats,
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
            "weekly_spearman_ic": ic_stats,
            "monte_carlo_vs_random": mc_stats,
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
        "weekly_spearman_ic": ic_stats,
        "monte_carlo_random_baseline": mc_stats,
        "simple_benchmarks": simple_benchmarks,
        "strategy_net": strat_stats,
        "strategy_gross": gross_stats,
        "benchmark_kse100": bm_stats,
        "sensitivity_grid": sensitivity,
        "disclosures": [
            "Survivorship bias: uses current KSE-100 constituents applied historically.",
            "Price returns only: cash dividends are excluded.",
            "Single ~16-month test period; net of costs ranker does not beat buy-and-hold.",
            "Decision-support academic simulation, not financial advice.",
        ],
    }
    save_model_artifact(
        "backtest",
        {"summary": summary, "history": bt_df.to_dict(orient="records")},
        metrics={
            "strategy_net": strat_stats,
            "benchmark_kse100": bm_stats,
            "weekly_spearman_ic": ic_stats,
            "monte_carlo_random_baseline": mc_stats,
        },
        metadata={"mode": mode, "top_n": n_hold, "transaction_cost_bps": cost_bps},
        models_dir=models_dir,
    )
    return summary
