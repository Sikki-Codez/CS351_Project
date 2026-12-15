"""Unified Stage 2 training runner for all 7 ML tasks + walk-forward backtest."""

from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path
from typing import Any

from src.backtest.engine import run_backtest
from src.config import Settings, get_settings
from src.evaluation.experiment_logger import generate_experiments_markdown, reset_experiment_log
from src.features.engineering import build_stock_features, load_datasets
from src.models import (
    association,
    classification,
    clustering,
    pca_reduction,
    recommendation,
    regression,
    timeseries,
)

logger = logging.getLogger(__name__)


def train_all(
    mode: str = "full",
    settings: Settings | None = None,
    models_dir: Path | None = None,
    results_csv: Path | None = None,
    save_plots: bool | None = None,
    write_markdown: bool = True,
) -> dict[str, Any]:
    """Train all 7 AlphaFlow ML tasks and run the walk-forward backtest."""
    cfg = settings or get_settings()
    do_plots = save_plots if save_plots is not None else (mode == "full")
    res_csv = results_csv or (cfg.experiments_dir / "results.csv")
    if write_markdown:
        reset_experiment_log(res_csv)

    logger.info("Loading datasets in '%s' mode...", mode)
    index_df, stocks_df, _ = load_datasets(mode=mode, settings=cfg)

    logger.info("Building strictly causal pooled stock features (5-day horizon)...")
    pooled_df, feat_meta = build_stock_features(stocks_df, index_df, horizon=5, mode=mode)
    logger.info(
        "Pooled feature table: %d rows across %d liquid stocks (excluded %d CA/low-liq rows)",
        feat_meta["final_feature_rows"],
        feat_meta["final_symbols"],
        feat_meta["rows_excluded_corporate_action_or_low_liquidity"],
    )

    outputs: dict[str, Any] = {"mode": mode, "feature_meta": feat_meta}

    logger.info("[1/8] Training Time Series (KSE-100 Naive vs ARIMA vs HistGradientBoosting)...")
    outputs["timeseries"] = timeseries.train(
        index_df, mode=mode, models_dir=models_dir, results_csv=res_csv, save_plots=do_plots
    )

    logger.info("[2/8] Training Classification (Next-5-day direction)...")
    outputs["classification"] = classification.train(
        pooled_df,
        feat_meta,
        mode=mode,
        models_dir=models_dir,
        results_csv=res_csv,
        save_plots=do_plots,
    )

    logger.info("[3/8] Training Regression (Next-5-day return & volatility)...")
    outputs["regression"] = regression.train(
        pooled_df,
        feat_meta,
        mode=mode,
        models_dir=models_dir,
        results_csv=res_csv,
        save_plots=do_plots,
    )

    logger.info("[4/8] Training Clustering (Stock segments & market volatility regimes)...")
    outputs["clustering"] = clustering.train(
        stocks_df,
        index_df,
        mode=mode,
        models_dir=models_dir,
        results_csv=res_csv,
        save_plots=do_plots,
    )

    logger.info("[5/8] Training PCA Dimensionality Reduction...")
    outputs["pca"] = pca_reduction.train(
        stocks_df, mode=mode, models_dir=models_dir, results_csv=res_csv, save_plots=do_plots
    )

    logger.info("[6/8] Mining Association Rules (Apriori vs FP-Growth)...")
    outputs["association"] = association.train(
        stocks_df,
        index_df,
        mode=mode,
        models_dir=models_dir,
        results_csv=res_csv,
        save_plots=do_plots,
    )

    logger.info("[7/8] Building Content-Based Stock Recommender...")
    outputs["recommendation"] = recommendation.train(
        stocks_df, mode=mode, models_dir=models_dir, results_csv=res_csv
    )

    logger.info("[8/8] Running Walk-Forward Cross-Sectional Backtest...")
    outputs["backtest"] = run_backtest(
        pooled_df,
        index_df,
        mode=mode,
        models_dir=models_dir,
        results_csv=res_csv,
        save_plots=do_plots,
    )

    if write_markdown:
        md_path = generate_experiments_markdown(
            results_csv=res_csv,
            backtest_summary=outputs["backtest"],
            regression_metrics=outputs["regression"]["metrics"],
        )
        logger.info("Generated experiment report at %s", md_path)

    return outputs


def main() -> None:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    )
    parser = argparse.ArgumentParser(description="Train all AlphaFlow ML tasks and backtest.")
    parser.add_argument("--mode", choices=["full", "sample"], default="full")
    args = parser.parse_args()
    out = train_all(mode=args.mode)
    print(json.dumps(out["backtest"], indent=2, default=str))


if __name__ == "__main__":
    main()
