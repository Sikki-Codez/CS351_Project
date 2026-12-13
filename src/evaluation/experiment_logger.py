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
) -> Path:
    """Render experiments/results.csv into a clean Markdown report at docs/experiments.md."""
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

    lines.extend(
        [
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
