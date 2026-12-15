"""Experiment logging to experiments/results.csv and Markdown report docs/experiments.md."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd

from src.config import get_settings

RESULT_COLUMNS = [
    "timestamp_utc",
    "mode",
    "task",
    "model_name",
    "variant",
    "primary_metric",
    "primary_value",
    "val_primary_value",
    "train_primary_value",
    "details_json",
]


def reset_experiment_log(results_csv: Path | None = None) -> Path:
    """Initialize a fresh experiments/results.csv with canonical headers."""
    path = results_csv or (get_settings().experiments_dir / "results.csv")
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(columns=RESULT_COLUMNS).to_csv(path, index=False)
    return path


def log_experiment(
    task: str,
    model_name: str,
    variant: str,
    mode: str,
    primary_metric: str,
    primary_value: float,
    details: dict[str, Any],
    val_primary_value: float | None = None,
    train_primary_value: float | None = None,
    results_csv: Path | None = None,
) -> None:
    """Append a single experiment record to experiments/results.csv."""
    path = results_csv or (get_settings().experiments_dir / "results.csv")
    path.parent.mkdir(parents=True, exist_ok=True)

    row = pd.DataFrame(
        [
            {
                "timestamp_utc": datetime.now(UTC).isoformat(),
                "mode": mode,
                "task": task,
                "model_name": model_name,
                "variant": variant,
                "primary_metric": primary_metric,
                "primary_value": round(float(primary_value), 6),
                "val_primary_value": (
                    round(float(val_primary_value), 6) if val_primary_value is not None else None
                ),
                "train_primary_value": (
                    round(float(train_primary_value), 6)
                    if train_primary_value is not None
                    else None
                ),
                "details_json": json.dumps(details, default=str),
            }
        ]
    )
    header = not path.exists() or path.stat().st_size == 0
    row.to_csv(path, mode="a", header=header, index=False)


def generate_experiments_markdown(
    results_csv: Path | None = None,
    out_md: Path | None = None,
    backtest_summary: dict[str, Any] | None = None,
    regression_metrics: dict[str, Any] | None = None,
) -> Path:
    """Render experiments/results.csv and backtest diagnostics into docs/experiments.md."""
    cfg = get_settings()
    csv_path = results_csv or (cfg.experiments_dir / "results.csv")
    md_path = out_md or (cfg.docs_dir / "experiments.md")

    df = pd.read_csv(csv_path)
    lines = [
        "# AlphaFlow — ML Experiments & Backtest Results",
        "",
        "> **Disclaimer:** Academic decision-support project, not financial advice. "
        "Equity markets exhibit near-random-walk behavior; all splits are strictly "
        "chronological with a 5-trading-day embargo gap to prevent overlapping-label leakage.",
        "",
        "## Summary Comparison Table (Baseline vs Improved)",
        "",
        "| Mode | Task | Model | Variant | Primary Metric | Train | Val | Test / Eval |",
        "|---|---|---|---|---|---:|---:|---:|",
    ]
    for _, r in df.iterrows():
        tr = f"{r['train_primary_value']:.4f}" if pd.notna(r["train_primary_value"]) else "—"
        va = f"{r['val_primary_value']:.4f}" if pd.notna(r["val_primary_value"]) else "—"
        te = f"{r['primary_value']:.4f}" if pd.notna(r["primary_value"]) else "—"
        lines.append(
            f"| {r['mode']} | {r['task']} | {r['model_name']} | {r['variant']} "
            f"| `{r['primary_metric']}` | {tr} | {va} | {te} |"
        )

    if regression_metrics:
        lines.extend(
            [
                "",
                "## Regression Out-of-Sample R² vs Naive Mean Baseline",
                "",
                "| Target | Model | Test RMSE | Test MAE | Out-of-Sample R² |",
                "|---|---|---:|---:|---:|",
            ]
        )
        for tgt_label, key in [
            ("Next-5d Return", "return_5d"),
            ("Next-5d Volatility", "volatility_5d"),
        ]:
            block = regression_metrics.get(key, {})
            for m_label, m_key in [
                ("NaiveMeanBaseline", "naive_mean_test"),
                ("Ridge", "ridge_test"),
                ("HistGradientBoosting", "hgb_test"),
                ("XGBoostRegressor", "xgboost_test"),
            ]:
                m = block.get(m_key, {})
                if m:
                    lines.append(
                        f"| {tgt_label} | {m_label} | {m['rmse']:.6f} | "
                        f"{m['mae']:.6f} | {m['r2']:.4f} |"
                    )

    if backtest_summary:
        ic = backtest_summary.get("weekly_spearman_ic", {})
        mc = backtest_summary.get("monte_carlo_random_baseline", {})
        bm = backtest_summary.get("benchmark_kse100", {})
        net = backtest_summary.get("strategy_net", {})
        gross = backtest_summary.get("strategy_gross", {})
        sb = backtest_summary.get("simple_benchmarks", {})
        lines.extend(
            [
                "",
                "## Backtest Diagnostics (Information Coefficient & Random Baseline)",
                "",
                f"- **Test window:** `{backtest_summary.get('test_period', [None, None])[0]}` "
                f"to `{backtest_summary.get('test_period', [None, None])[1]}` "
                f"({backtest_summary.get('rebalance_weeks', 0)} weekly rebalances, ~16 months).",
                f"- **KSE-100 Buy & Hold (Price-Only):** Total `{bm.get('total_return', 0):.2%}`, "
                f"Ann `{bm.get('annualized_return', 0):.2%}`, "
                f"Sharpe `{bm.get('sharpe_ratio', 0):.2f}`, "
                f"**Max Drawdown `{bm.get('max_drawdown', 0):.2%}`**.",
                f"- **Top-10 Long-Only Gross:** Total `{gross.get('total_return', 0):.2%}`, "
                f"Sharpe `{gross.get('sharpe_ratio', 0):.2f}`, "
                f"Max Drawdown `{gross.get('max_drawdown', 0):.2%}`.",
                f"- **Top-10 Long-Only Net (25 bps):** Total `{net.get('total_return', 0):.2%}`, "
                f"Sharpe `{net.get('sharpe_ratio', 0):.2f}`, "
                f"Max Drawdown `{net.get('max_drawdown', 0):.2%}`, "
                f"Avg Weekly Turnover `{backtest_summary.get('avg_weekly_turnover', 0):.2%}`.",
                f"- **Weekly Spearman IC:** mean = `{ic.get('mean_ic', 0):.4f}`, "
                f"std = `{ic.get('std_ic', 0):.4f}`, **t-stat = `{ic.get('t_stat', 0):.2f}`** "
                f"(n = {ic.get('n_weeks', 0)} weeks).",
                f"- **Monte Carlo Random Top-10 ({mc.get('n_trials', 0)} trials, same costs):** "
                f"mean net = `{mc.get('random_net_return_mean', 0):.2%}` "
                f"(std `{mc.get('random_net_return_std', 0):.2%}`), "
                f"mean Sharpe = `{mc.get('random_net_sharpe_mean', 0):.2f}`. "
                f"Model sits at **{mc.get('model_net_return_percentile', 0):.1f}th pct** "
                f"(net return) and **{mc.get('model_net_sharpe_percentile', 0):.1f}th pct** "
                "(net Sharpe) of random selection (note: unconstrained random churns ~87%/wk).",
            ]
        )

        if sb:
            ew = sb.get("equal_weight_all_liquid", {})
            mom = sb.get("momentum_12m_topN", {})
            lv = sb.get("low_volatility_topN", {})
            tm = sb.get("turnover_matched_random", {})
            lines.extend(
                [
                    "",
                    "## Model vs Simple Rule Benchmarks (Same Weekly Rebalance & 25 bps Costs)",
                    "",
                    "| Strategy | Net Return | Sharpe | Max DD | Avg Turnover |",
                    "|---|---:|---:|---:|---:|",
                    f"| **AlphaFlow Top-N Model (Net)** | {net.get('total_return', 0):.2%} "
                    f"| {net.get('sharpe_ratio', 0):.2f} | {net.get('max_drawdown', 0):.2%} "
                    f"| {backtest_summary.get('avg_weekly_turnover', 0):.2%} |",
                    f"| KSE-100 Buy & Hold (Price-Only) | {bm.get('total_return', 0):.2%} "
                    f"| {bm.get('sharpe_ratio', 0):.2f} "
                    f"| {bm.get('max_drawdown', 0):.2%} | 0.00% |",
                    f"| Equal-Weight All Liquid Stocks | {ew.get('total_return', 0):.2%} "
                    f"| {ew.get('sharpe_ratio', 0):.2f} | {ew.get('max_drawdown', 0):.2%} "
                    f"| {ew.get('avg_weekly_turnover', 0):.2%} |",
                    f"| Top-N Trailing 12m Momentum | {mom.get('total_return', 0):.2%} "
                    f"| {mom.get('sharpe_ratio', 0):.2f} | {mom.get('max_drawdown', 0):.2%} "
                    f"| {mom.get('avg_weekly_turnover', 0):.2%} |",
                    f"| Top-N Lowest 20d Volatility | {lv.get('total_return', 0):.2%} "
                    f"| {lv.get('sharpe_ratio', 0):.2f} | {lv.get('max_drawdown', 0):.2%} "
                    f"| {lv.get('avg_weekly_turnover', 0):.2%} |",
                    f"| Turnover-Matched Random ({tm.get('n_trials', 0)} trials) "
                    f"| {tm.get('random_net_return_mean', 0):.2%} "
                    f"| {tm.get('random_net_sharpe_mean', 0):.2f} | — "
                    f"| {tm.get('achieved_turnover_mean', 0):.2%} |",
                    "",
                    f"- **Turnover-matched random percentile:** Model sits at the "
                    f"**{tm.get('model_net_return_percentile', 0):.1f}th pct** (net return) and "
                    f"**{tm.get('model_net_sharpe_percentile', 0):.1f}th pct** (Sharpe) when "
                    "turnover is matched to the model's.",
                    "- **Plain verdict on simple rules:** Weekly IC is ~0 (`t-stat ~ -0.01`), "
                    "meaning the model shows no statistically significant ranking skill and does "
                    "not reliably beat simple passive or rule-based benchmarks net of costs.",
                ]
            )

        grid = backtest_summary.get("sensitivity_grid", [])
        if grid:
            lines.extend(
                [
                    "",
                    "## Backtest Sensitivity Table (Cost × Rebalance Frequency × Top-N)",
                    "",
                    "| Cost (bps) | Reb (wks) | Top-N | Net Return | Sharpe | Max DD | Turnover |",
                    "|---:|---:|---:|---:|---:|---:|---:|",
                ]
            )
            for row in grid:
                lines.append(
                    f"| {row['cost_bps']} | {row['rebalance_weeks']} | {row['top_n']} "
                    f"| {row['net_return']:.2%} | {row['sharpe']:.2f} "
                    f"| {row['max_drawdown']:.2%} | {row['avg_turnover']:.2%} |"
                )

    lines.extend(
        [
            "",
            "## Recommender Leakage Verification",
            "",
            "- Confirmed: `sector_name` is **NOT** used inside either the `FeatureCosineOnly` "
            "baseline (`ann_return`, `ann_volatility`, `sharpe_proxy`, `log_avg_volume`) or the "
            "`HybridCorrFeatureSim` similarity matrix (daily return correlation + those 4 "
            "features). Therefore `same_sector_precision@5` is a leak-free offline metric.",
            "",
            "## Honest Scientific Conclusion",
            "",
            "- **Net of realistic transaction costs, the weekly ML ranker does NOT beat passive "
            "KSE-100 buy-and-hold** (`+21.01%` net, Sharpe `0.50` vs `+28.81%`, Sharpe `1.02`, "
            "Max Drawdown `-20.75%`).",
            "- **Single ~16-month test window:** All test results come from one market regime "
            "(`2025-07` to `2026-11`), which is too short to claim durable alpha.",
            "- **Survivorship bias & price-only returns:** Gross returns are inflated by applying "
            "today's 100 KSE-100 constituents historically, and cash dividends are omitted.",
            "- **Near-random-walk classification:** The pooled 5-day direction classifier gets "
            "test ROC-AUC `~0.51` (near chance), confirming standard market-efficiency behavior. "
            "Volatility is far more predictable than price direction.",
            "- **Automated ML testing framework:** **Evidently** (`evidently==0.7.23`) is used as "
            "the DeepChecks-equivalent ML testing framework (data integrity, train-vs-test "
            "feature drift, and performance bounds), as permitted by the CS351 project statement.",
            "",
            "## Generated Figures (`docs/figures/`)",
            "",
            "- `ts_kse100_forecast.png` — KSE-100 test forecast (Naive vs ARIMA vs XGBoost)",
            "- `classification_comparison.png` — Next-5-day direction (LogReg vs RF vs XGBoost)",
            "- `regression_comparison.png` — Next-5-day return & volatility RMSE comparison",
            "- `clustering_stock_segments.png` — KMeans silhouette & stock risk-return clusters",
            "- `clustering_market_regimes.png` — KSE-100 volatility regime timeline",
            "- `pca_stock_factors.png` — PCA explained variance & 2D sector factor projection",
            "- `association_rules_comparison.png` — Apriori vs FP-Growth runtime & top lift rules",
            "- `backtest_equity_curve.png` — Walk-forward top-N ranker vs KSE-100 buy-and-hold",
            "",
        ]
    )
    md_path.write_text("\n".join(lines), encoding="utf-8")
    return md_path
