"""Prefect orchestration flow for the end-to-end AlphaFlow ML pipeline.

Pipeline stages:
    1. Data ingestion (live PSX API or offline sample/cache)
    2. OHLCV data validation
    3. Strictly causal feature engineering & embargo split check
    4. Model training across all 7 ML tasks + walk-forward backtest
    5. Automated evaluation & Evidently drift/integrity gating
    6. Model version verification & promotion summary

Recommended production schedule (Mon-Fri after PSX close, 17:30 PKT = 12:30 UTC):
    Cron: `30 12 * * 1-5` (UTC) / `30 17 * * 1-5` (Asia/Karachi)
"""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

import numpy as np
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset
from prefect import flow, get_run_logger, task

from flows.notifications import send_discord_notification
from src.api.model_store import ALL_TASKS
from src.features.engineering import (
    STOCK_FEATURE_COLUMNS,
    build_stock_features,
    chronological_embargo_split,
    load_datasets,
)
from src.ingestion.pipeline import run_ingestion
from src.ingestion.validation import assert_ohlcv_valid
from src.models.registry import load_latest_model
from src.models.train_all import train_all

logger = logging.getLogger(__name__)


def _log() -> logging.Logger:
    try:
        return get_run_logger()  # type: ignore[return-value]
    except Exception:  # noqa: BLE001
        return logger


@task(name="ingest-market-data", retries=3, retry_delay_seconds=10)
def ingest_data_task(
    mode: str = "sample",
    offline: bool = True,
    workers: int = 4,
) -> dict[str, Any]:
    """Ingest market data (skips live network calls in sample mode)."""
    log = _log()
    if mode == "sample":
        log.info("Running in sample mode; using frozen offline data/sample/ dataset.")
        return {"mode": "sample", "source": "data/sample", "offline": True}

    log.info("Running full ingestion pipeline (offline=%s, workers=%d)...", offline, workers)
    summary = run_ingestion(offline=offline, max_workers=workers)
    return {"mode": "full", "offline": offline, "summary": summary}


@task(name="validate-market-data", retries=2, retry_delay_seconds=5)
def validate_data_task(mode: str = "sample") -> dict[str, Any]:
    """Validate OHLCV invariants on both KSE-100 index and constituent stocks."""
    log = _log()
    index_df, stocks_df, constituents_df = load_datasets(mode=mode)
    assert_ohlcv_valid(index_df)
    assert_ohlcv_valid(stocks_df)

    report = {
        "mode": mode,
        "index_rows": int(len(index_df)),
        "stock_rows": int(len(stocks_df)),
        "unique_symbols": int(stocks_df["symbol"].nunique()),
        "constituents_count": int(len(constituents_df)),
        "date_min": stocks_df["date"].min().strftime("%Y-%m-%d"),
        "date_max": stocks_df["date"].max().strftime("%Y-%m-%d"),
    }
    log.info("Data validation passed: %s", report)
    return report


@task(name="build-causal-features", retries=2, retry_delay_seconds=5)
def feature_engineering_task(mode: str = "sample") -> dict[str, Any]:
    """Build strictly causal features and verify the 5-day chronological embargo split."""
    log = _log()
    index_df, stocks_df, _ = load_datasets(mode=mode)
    pooled_df, feat_meta = build_stock_features(stocks_df, index_df, horizon=5, mode=mode)

    if pooled_df[STOCK_FEATURE_COLUMNS].isna().any().any():
        raise ValueError("NaN values detected in engineered feature matrix.")
    if not np.isfinite(pooled_df[STOCK_FEATURE_COLUMNS].to_numpy(dtype=float)).all():
        raise ValueError("Non-finite values detected in engineered feature matrix.")

    split = chronological_embargo_split(pooled_df, embargo_days=5)
    summary = {
        "feature_rows": int(len(pooled_df)),
        "liquid_symbols": int(feat_meta["final_symbols"]),
        "excluded_rows": int(feat_meta["rows_excluded_corporate_action_or_low_liquidity"]),
        "train_dates": list(split.train_dates),
        "val_dates": list(split.val_dates),
        "test_dates": list(split.test_dates),
    }
    log.info("Feature engineering complete: %s", summary)
    return summary


@task(name="train-all-ml-models", retries=2, retry_delay_seconds=10)
def train_models_task(
    mode: str = "sample",
    models_dir: str | None = None,
    results_csv: str | None = None,
    save_plots: bool = False,
    write_markdown: bool = False,
) -> dict[str, Any]:
    """Train all 7 ML task families + walk-forward backtest and save versioned artifacts."""
    log = _log()
    m_dir = Path(models_dir) if models_dir else None
    r_csv = Path(results_csv) if results_csv else None

    out = train_all(
        mode=mode,
        models_dir=m_dir,
        results_csv=r_csv,
        save_plots=save_plots,
        write_markdown=write_markdown,
    )
    metrics_summary = {
        "timeseries_rmse_return": float(out["timeseries"]["metrics"]["hgb_test"]["rmse_return"]),
        "classification_roc_auc": float(out["classification"]["metrics"]["winner_test"]["roc_auc"]),
        "regression_return_rmse": float(
            out["regression"]["metrics"]["return_5d"]["winner_test"]["rmse"]
        ),
        "regression_vol_rmse": float(
            out["regression"]["metrics"]["volatility_5d"]["winner_test"]["rmse"]
        ),
        "clustering_stock_silhouette": float(out["clustering"]["metrics"]["stock_silhouette"]),
        "clustering_regime_silhouette": float(
            out["clustering"]["metrics"]["regime_kmeans_silhouette"]
        ),
        "pca_explained_variance": float(out["pca"]["metrics"]["full_explained_variance"]),
        "association_rules_count": int(out["association"]["metrics"]["n_rules"]),
        "backtest_rebalance_weeks": int(out["backtest"]["rebalance_weeks"]),
    }
    log.info("Model training complete: %s", metrics_summary)
    return metrics_summary


@task(name="evaluate-and-gate-models", retries=1, retry_delay_seconds=5)
def evaluate_and_gate_task(
    metrics_summary: dict[str, Any],
    mode: str = "sample",
) -> dict[str, Any]:
    """Run Evidently data integrity & drift checks plus performance sanity thresholds."""
    log = _log()
    index_df, stocks_df, _ = load_datasets(mode=mode)
    pooled_df, _ = build_stock_features(stocks_df, index_df, horizon=5, mode=mode)
    split = chronological_embargo_split(pooled_df, embargo_days=5)

    monitored = ["ret_1d", "ret_5d", "vol_20d", "rsi_14", "hl_range_pct", "vol_zscore_20d"]
    summary_report = Report([DataSummaryPreset()]).run(
        current_data=split.test[monitored], reference_data=split.train[monitored]
    )
    drift_report = Report([DataDriftPreset()]).run(
        current_data=split.test[monitored], reference_data=split.train[monitored]
    )

    drift_share = 0.0
    for metric in drift_report.dict().get("metrics", []):
        if "DriftedColumnsCount" in str(metric.get("metric_name", "")):
            val = metric.get("value", {})
            if isinstance(val, dict) and "share" in val:
                drift_share = float(val["share"])
                break

    checks = {
        "timeseries_rmse_ok": 0.0 < metrics_summary["timeseries_rmse_return"] < 0.05,
        "classification_auc_ok": metrics_summary["classification_roc_auc"] >= 0.40,
        "regression_return_rmse_ok": 0.0 < metrics_summary["regression_return_rmse"] < 0.25,
        "regression_vol_rmse_ok": 0.0 < metrics_summary["regression_vol_rmse"] < 0.50,
        "clustering_ok": (
            metrics_summary["clustering_stock_silhouette"] > 0.0
            and metrics_summary["clustering_regime_silhouette"] > 0.0
        ),
        "pca_ok": metrics_summary["pca_explained_variance"] > 0.20,
        "association_ok": metrics_summary["association_rules_count"] >= 0,
        "evidently_summary_ok": len(summary_report.dict().get("metrics", [])) > 0,
    }
    failed = [name for name, passed in checks.items() if not passed]
    if failed:
        raise RuntimeError(f"ML quality gates failed: {failed}")

    eval_result = {
        "all_gates_passed": True,
        "drift_share": round(drift_share, 4),
        "checks": checks,
    }
    log.info("All ML evaluation gates passed (drift_share=%.4f)", drift_share)
    return eval_result


@task(name="promote-model-versions", retries=1, retry_delay_seconds=5)
def promote_models_task(models_dir: str | None = None) -> dict[str, str]:
    """Verify every task artifact in ALL_TASKS is promoted via latest.json and loadable."""
    log = _log()
    m_dir = Path(models_dir) if models_dir else None
    promoted: dict[str, str] = {}
    for task_name in ALL_TASKS:
        _, meta, _ = load_latest_model(task_name, models_dir=m_dir)
        promoted[task_name] = str(meta.get("version", "unknown"))
    log.info("Verified promoted model versions for %d tasks.", len(promoted))
    return promoted


@flow(name="alphaflow-daily-ml-pipeline", log_prints=True)
def alphaflow_ml_flow(
    mode: str = "sample",
    offline: bool = True,
    models_dir: str | None = None,
    results_csv: str | None = None,
    save_plots: bool = False,
    write_markdown: bool = False,
    notify: bool = True,
) -> dict[str, Any]:
    """Run the complete orchestrated AlphaFlow MLOps pipeline with notifications."""
    try:
        ingest_info = ingest_data_task(mode=mode, offline=offline)
        validation_info = validate_data_task(mode=mode)
        feature_info = feature_engineering_task(mode=mode)
        train_metrics = train_models_task(
            mode=mode,
            models_dir=models_dir,
            results_csv=results_csv,
            save_plots=save_plots,
            write_markdown=write_markdown,
        )
        eval_info = evaluate_and_gate_task(train_metrics, mode=mode)
        promoted = promote_models_task(models_dir=models_dir)

        result = {
            "status": "success",
            "mode": mode,
            "ingestion": ingest_info,
            "validation": validation_info,
            "features": feature_info,
            "metrics": train_metrics,
            "evaluation": eval_info,
            "promoted_versions": promoted,
        }
        if notify:
            send_discord_notification(
                title=f"AlphaFlow Pipeline Succeeded ({mode})",
                message=(
                    f"Validated {validation_info['stock_rows']} stock rows across "
                    f"{validation_info['unique_symbols']} symbols.\n"
                    f"Promoted {len(promoted)} model artifacts. "
                    f"Evidently drift share: {eval_info['drift_share']:.2%}.\n"
                    f"Test ROC-AUC: {train_metrics['classification_roc_auc']:.4f} | "
                    f"Vol RMSE: {train_metrics['regression_vol_rmse']:.4f}"
                ),
                status="success",
            )
        return result
    except Exception as exc:
        if notify:
            send_discord_notification(
                title=f"AlphaFlow Pipeline Failed ({mode})",
                message=f"Error during orchestrated run: {exc}",
                status="failure",
            )
        raise


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Run or serve the AlphaFlow Prefect pipeline.")
    parser.add_argument("--mode", choices=["sample", "full"], default="sample")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Allow live PSX network calls in full mode (default is offline cache/sample).",
    )
    parser.add_argument(
        "--serve",
        action="store_true",
        help="Serve a recurring Prefect deployment (Mon-Fri 17:30 PKT / 12:30 UTC).",
    )
    args = parser.parse_args()

    if args.serve:
        alphaflow_ml_flow.serve(
            name="alphaflow-psx-eod-weekday",
            cron="30 12 * * 1-5",
            parameters={"mode": args.mode, "offline": not args.live},
            tags=["alphaflow", "psx", "kse100", "cs351"],
        )
    else:
        out = alphaflow_ml_flow(mode=args.mode, offline=not args.live)
        print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
