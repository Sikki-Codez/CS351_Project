"""Train all 7 ML tasks, log experiments, generate figures and docs/experiments.md.

Usage:
    python -m src.models.train_all --mode raw
    python -m src.models.train_all --mode sample
"""

from __future__ import annotations

import argparse
import logging
from typing import Any

from src.config import get_settings
from src.evaluation.experiment_logger import generate_experiments_markdown, reset_results_log
from src.models import (
    association,
    balance,
    churn,
    clustering,
    kse100,
    pca_reduction,
    recommendation,
)

logger = logging.getLogger(__name__)


def run_all_training(
    *,
    mode: str | None = None,
    reset_log: bool = True,
    save_plots: bool = True,
    write_markdown: bool = True,
    ann_epochs: int | None = None,
) -> dict[str, Any]:
    """Execute training and evaluation for all 7 ML tasks in order."""
    settings = get_settings()
    resolved_mode = mode or settings.data_mode

    if reset_log:
        reset_results_log()

    summary: dict[str, Any] = {}

    logger.info("[1/7] Training Bank Churn Classification (mode=%s)...", resolved_mode)
    summary["churn"] = churn.train(
        mode=resolved_mode,
        ann_epochs=ann_epochs,
        run_leakage_ablation=True,
        save_plot=save_plots,
    )

    logger.info("[2/7] Training Bank Balance Regression (mode=%s)...", resolved_mode)
    summary["balance"] = balance.train(mode=resolved_mode, save_plot=save_plots)

    logger.info("[3/7] Training Bank KMeans & Retail RFM Clustering (mode=%s)...", resolved_mode)
    summary["clustering"] = clustering.train(mode=resolved_mode, save_plot=save_plots)

    logger.info("[4/7] Training Bank PCA Dimensionality Reduction (mode=%s)...", resolved_mode)
    summary["pca"] = pca_reduction.train(mode=resolved_mode, save_plot=save_plots)

    logger.info("[5/7] Training Retail Association Rules (mode=%s)...", resolved_mode)
    summary["association"] = association.train(mode=resolved_mode, save_plot=save_plots)

    logger.info("[6/7] Training Retail Item-Based CF Recommender (mode=%s)...", resolved_mode)
    summary["recommendation"] = recommendation.train(mode=resolved_mode)

    logger.info("[7/7] Training KSE-100 Time Series Forecasting (mode=%s)...", resolved_mode)
    summary["kse100"] = kse100.train(mode=resolved_mode, save_plot=save_plots)

    if write_markdown:
        md_path = generate_experiments_markdown()
        logger.info("Generated experiment report: %s", md_path)

    return summary


def main() -> None:
    """CLI entrypoint for training all tasks."""
    parser = argparse.ArgumentParser(description="Train all 7 Financial Intelligence ML tasks.")
    parser.add_argument(
        "--mode",
        choices=["raw", "sample"],
        default=None,
        help="Dataset mode ('raw' or 'sample'). Defaults to DATA_MODE env var.",
    )
    parser.add_argument(
        "--ann-epochs",
        type=int,
        default=None,
        help="Override Keras ANN epochs (defaults to 25 for raw, 5 for sample).",
    )
    parser.add_argument(
        "--no-plots",
        action="store_true",
        help="Skip regenerating figures in docs/figures/.",
    )
    parser.add_argument(
        "--no-markdown",
        action="store_true",
        help="Skip regenerating docs/experiments.md.",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    results = run_all_training(
        mode=args.mode,
        reset_log=True,
        save_plots=not args.no_plots,
        write_markdown=not args.no_markdown,
        ann_epochs=args.ann_epochs,
    )

    print("\n=== Training Complete ===")
    for task_name, info in results.items():
        if task_name == "clustering":
            print(
                f"  clustering_bank : v={info['bank_clustering']['version']} "
                f"| metrics={info['bank_clustering']['metrics']}"
            )
            print(
                f"  clustering_rfm  : v={info['rfm_clustering']['version']} "
                f"| metrics={info['rfm_clustering']['metrics']}"
            )
        else:
            print(f"  {task_name:<16}: v={info['version']} | metrics={info['metrics']}")


if __name__ == "__main__":
    main()

