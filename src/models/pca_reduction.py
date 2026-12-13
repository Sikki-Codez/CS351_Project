"""Dimensionality reduction via PCA on standardized bank numeric features."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.bank_features import BANK_BASE_NUMERIC_COLS, get_bank_clustering_features
from src.ingestion.bank import load_clean_bank_data
from src.models.registry import load_latest_artifact, save_versioned_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _plot_pca_analysis(
    full_ratios: np.ndarray,
    coords_2d: np.ndarray,
    exited: np.ndarray,
    n_90: int,
    output_path: Path,
) -> None:
    """Save explained variance scree/cumulative curve and 2D PC1-PC2 scatter."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    comps = np.arange(1, len(full_ratios) + 1)
    cum_var = np.cumsum(full_ratios)
    axes[0].bar(comps, full_ratios, alpha=0.65, label="Individual Variance")
    axes[0].plot(comps, cum_var, marker="o", color="#d62728", linewidth=2, label="Cumulative")
    axes[0].axhline(0.90, color="green", linestyle="--", label="90% Threshold")
    axes[0].axvline(n_90, color="gray", linestyle=":", label=f"n={n_90} comps")
    axes[0].set_title("Bank Numeric Features — PCA Explained Variance")
    axes[0].set_xlabel("Principal Component")
    axes[0].set_ylabel("Explained Variance Ratio")
    axes[0].set_ylim(0, 1.05)
    axes[0].legend()

    for cls, label, color in ((0, "Retained (0)", "#1f77b4"), (1, "Churned (1)", "#ff7f0e")):
        mask = exited == cls
        axes[1].scatter(
            coords_2d[mask, 0],
            coords_2d[mask, 1],
            alpha=0.35,
            s=14,
            label=label,
            c=color,
        )
    axes[1].set_title("2D PCA Projection Colored by Churn")
    axes[1].set_xlabel(f"PC1 ({full_ratios[0] * 100:.1f}% var)")
    axes[1].set_ylabel(f"PC2 ({full_ratios[1] * 100:.1f}% var)")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train(
    *,
    mode: str | None = None,
    variance_threshold: float = 0.90,
    save_plot: bool = True,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare 2-component visualization PCA (baseline) vs 90%-variance PCA (improved)."""
    settings = get_settings()
    resolved_mode = mode or settings.data_mode

    df_clean = load_clean_bank_data(mode=resolved_mode)
    x_num = get_bank_clustering_features(df_clean)
    y_exited = df_clean["Exited"].to_numpy()

    # Baseline: 2-component PCA (for 2D visualization)
    t0 = time.perf_counter()
    pca_2d = Pipeline(steps=[("scaler", StandardScaler()), ("pca", PCA(n_components=2))])
    coords_2d = pca_2d.fit_transform(x_num)
    base_elapsed = time.perf_counter() - t0
    base_cum_var = float(np.sum(pca_2d.named_steps["pca"].explained_variance_ratio_))
    base_metrics = {
        "n_components": 2,
        "cumulative_explained_variance": round(base_cum_var, 4),
    }
    log_experiment(
        data_mode=resolved_mode,
        task="pca",
        model_name="PCA_2D",
        role="baseline",
        primary_metric_name="cumulative_explained_variance",
        primary_metric_value=base_metrics["cumulative_explained_variance"],
        metrics=base_metrics,
        train_time_sec=base_elapsed,
        notes="2-component projection for 2D visual inspection",
        experiments_dir=experiments_dir,
    )

    # Improved: retain >= variance_threshold of total variance
    t0 = time.perf_counter()
    pca_opt = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("pca", PCA(n_components=variance_threshold, svd_solver="full")),
        ]
    )
    pca_opt.fit(x_num)
    imp_elapsed = time.perf_counter() - t0
    opt_pca_step = pca_opt.named_steps["pca"]
    n_opt = int(opt_pca_step.n_components_)
    opt_cum_var = float(np.sum(opt_pca_step.explained_variance_ratio_))
    imp_metrics = {
        "n_components": n_opt,
        "cumulative_explained_variance": round(opt_cum_var, 4),
    }
    log_experiment(
        data_mode=resolved_mode,
        task="pca",
        model_name=f"PCA_Var{int(variance_threshold * 100)}",
        role="improved",
        primary_metric_name="cumulative_explained_variance",
        primary_metric_value=imp_metrics["cumulative_explained_variance"],
        metrics=imp_metrics,
        train_time_sec=imp_elapsed,
        notes=f"Retains >= {int(variance_threshold * 100)}% variance ({n_opt}/{x_num.shape[1]} dims)",
        experiments_dir=experiments_dir,
    )

    if save_plot:
        full_pca = Pipeline(steps=[("scaler", StandardScaler()), ("pca", PCA())])
        full_pca.fit(x_num)
        full_ratios = full_pca.named_steps["pca"].explained_variance_ratio_
        _plot_pca_analysis(
            full_ratios,
            coords_2d,
            y_exited,
            n_opt,
            settings.figures_dir / "bank_pca_analysis.png",
        )

    artifact = {
        "model_name": f"PCA_Var{int(variance_threshold * 100)}",
        "pipeline": pca_opt,
        "feature_columns": list(x_num.columns),
        "explained_variance_ratio": [
            round(float(v), 4) for v in opt_pca_step.explained_variance_ratio_
        ],
    }
    version, version_dir = save_versioned_artifact(
        task="pca",
        artifact=artifact,
        metrics=imp_metrics,
        metadata={"data_mode": resolved_mode},
        models_dir=models_dir,
    )

    return {
        "task": "pca",
        "version": version,
        "version_dir": str(version_dir),
        "metrics": imp_metrics,
    }


def predict(
    records: pd.DataFrame | list[dict[str, Any]],
    *,
    artifact: dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Project numeric bank records into principal component coordinates."""
    if artifact is None:
        artifact, info = load_latest_artifact("pca", models_dir=models_dir)
        version = info["version"]
    else:
        version = artifact.get("version", "in_memory")

    df = pd.DataFrame(records) if isinstance(records, list) else records.copy()
    feature_cols = artifact.get("feature_columns", list(BANK_BASE_NUMERIC_COLS))
    transformed = artifact["pipeline"].transform(df[feature_cols].astype(float))

    return [
        {
            "components": [round(float(v), 4) for v in row],
            "model_name": artifact["model_name"],
            "model_version": version,
        }
        for row in transformed
    ]

