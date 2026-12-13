"""Task 5: Dimensionality Reduction (PCA on KSE-100 Stock Return Matrix)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.ingestion.validation import filter_liquid_universe
from src.models.registry import save_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def train(
    stocks_df: pd.DataFrame,
    mode: str = "full",
    models_dir: Path | None = None,
    results_csv: Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Fit PCA on standardized daily stock returns to extract market and sector factors."""
    min_days = 500 if mode == "full" else 250
    min_vol = 50_000.0 if mode == "full" else 10_000.0
    liquid_df, _ = filter_liquid_universe(stocks_df, min_days=min_days, min_mean_volume=min_vol)

    work = liquid_df.sort_values(["symbol", "date"]).copy()
    work["ret"] = work.groupby("symbol")["close"].pct_change()
    if "is_extreme_jump" in work.columns:
        work.loc[work["is_extreme_jump"].astype(bool), "ret"] = np.nan

    ret_matrix = work.pivot_table(index="date", columns="symbol", values="ret")
    # Keep dates where at least 70% of liquid stocks have valid returns, fill remaining NaN with 0
    ret_matrix = ret_matrix.dropna(thresh=int(0.7 * ret_matrix.shape[1])).fillna(0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(ret_matrix)

    # Baseline: 2-component PCA
    pca_base = PCA(n_components=2, random_state=42)
    pca_base.fit(X_scaled)
    var_2d = float(np.sum(pca_base.explained_variance_ratio_))

    # Improved: multi-factor PCA (up to 10 components)
    n_comp = min(10, ret_matrix.shape[1], ret_matrix.shape[0] - 1)
    pca_full = PCA(n_components=n_comp, random_state=42)
    pca_full.fit(X_scaled)
    cum_var = np.cumsum(pca_full.explained_variance_ratio_)
    var_full = float(cum_var[-1])

    sector_map = (
        liquid_df.groupby("symbol")["sector_name"].last().fillna("UNKNOWN").to_dict()
        if "sector_name" in liquid_df.columns
        else {}
    )
    loadings_df = pd.DataFrame(
        pca_full.components_[:2].T,
        index=ret_matrix.columns,
        columns=["PC1_Market", "PC2_Sector"],
    )
    loadings_df["sector_name"] = loadings_df.index.map(sector_map).fillna("UNKNOWN")

    log_experiment(
        task="pca_return_factors",
        model_name="PCA(n=2)",
        variant="baseline",
        mode=mode,
        primary_metric="explained_variance",
        primary_value=var_2d,
        details={"pc1_var": round(float(pca_base.explained_variance_ratio_[0]), 4)},
        results_csv=results_csv,
    )
    log_experiment(
        task="pca_return_factors",
        model_name=f"PCA(n={n_comp})",
        variant="improved",
        mode=mode,
        primary_metric="explained_variance",
        primary_value=var_full,
        details={
            "n_components": n_comp,
            "explained_variance_ratio": [
                round(float(v), 4) for v in pca_full.explained_variance_ratio_
            ],
            "cumulative_variance": [round(float(v), 4) for v in cum_var],
        },
        results_csv=results_csv,
    )

    if save_plots:
        fig_dir = get_settings().docs_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        comps = np.arange(1, n_comp + 1)
        axes[0].bar(comps, pca_full.explained_variance_ratio_ * 100, color="#3498db", alpha=0.8)
        axes[0].plot(comps, cum_var * 100, color="#c0392b", marker="o", label="Cumulative %")
        axes[0].set_title("PCA Explained Variance on Stock Returns")
        axes[0].set_xlabel("Principal Component")
        axes[0].set_ylabel("Variance Explained (%)")
        axes[0].legend()

        top_sectors = loadings_df["sector_name"].value_counts().head(5).index.tolist()
        for sec in top_sectors:
            sub = loadings_df[loadings_df["sector_name"] == sec]
            axes[1].scatter(sub["PC1_Market"], sub["PC2_Sector"], label=sec[:22], s=55, alpha=0.85)
        other = loadings_df[~loadings_df["sector_name"].isin(top_sectors)]
        if not other.empty:
            axes[1].scatter(
                other["PC1_Market"],
                other["PC2_Sector"],
                label="Other",
                color="#95a5a6",
                s=35,
                alpha=0.6,
            )
        axes[1].axhline(0, color="gray", linestyle="--", linewidth=0.8)
        axes[1].axvline(0, color="gray", linestyle="--", linewidth=0.8)
        axes[1].set_title("Stock Factor Loadings (PC1 Market vs PC2 Sector)")
        axes[1].set_xlabel("PC1 Loading (Broad Market Factor)")
        axes[1].set_ylabel("PC2 Loading (Sector Rotation Factor)")
        axes[1].legend(fontsize=7)
        plt.tight_layout()
        fig.savefig(fig_dir / "pca_stock_factors.png", dpi=150)
        plt.close(fig)

    artifact = {
        "pca": pca_full,
        "scaler": scaler,
        "symbols": list(ret_matrix.columns),
        "loadings": loadings_df.reset_index()
        .rename(columns={"index": "symbol"})
        .to_dict(orient="records"),
    }
    metrics = {
        "baseline_2d_explained_variance": round(var_2d, 4),
        "full_explained_variance": round(var_full, 4),
        "pc1_market_factor_variance": round(float(pca_full.explained_variance_ratio_[0]), 4),
        "n_components": n_comp,
    }
    metadata = {
        "mode": mode,
        "n_symbols": len(ret_matrix.columns),
        "n_trading_days": len(ret_matrix),
    }
    version_dir = save_model_artifact("pca", artifact, metrics, metadata, models_dir=models_dir)
    return {"version_dir": str(version_dir), "metrics": metrics}


def predict(artifact: dict[str, Any], returns_df: pd.DataFrame) -> np.ndarray:
    """Project a stock-return DataFrame onto the fitted principal components."""
    aligned = returns_df.reindex(columns=artifact["symbols"]).fillna(0.0)
    return artifact["pca"].transform(artifact["scaler"].transform(aligned))
