"""Customer segmentation: Bank KMeans (elbow + silhouette) and Retail RFM KMeans."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.bank_features import BANK_BASE_NUMERIC_COLS, get_bank_clustering_features
from src.features.retail_features import build_rfm_table
from src.ingestion.bank import load_clean_bank_data
from src.ingestion.retail import load_clean_retail_data
from src.models.registry import load_latest_artifact, save_versioned_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _plot_bank_kmeans_selection(
    k_values: list[int],
    inertias: list[float],
    silhouettes: list[float],
    best_k: int,
    output_path: Path,
) -> None:
    """Save side-by-side Elbow (Inertia) and Silhouette score curves."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    axes[0].plot(k_values, inertias, marker="o", linewidth=2)
    axes[0].axvline(best_k, color="red", linestyle="--", label=f"Selected k={best_k}")
    axes[0].set_title("Bank Customer KMeans — Elbow Curve")
    axes[0].set_xlabel("Number of Clusters (k)")
    axes[0].set_ylabel("Inertia")
    axes[0].legend()

    axes[1].plot(k_values, silhouettes, marker="s", color="#2ca02c", linewidth=2)
    axes[1].axvline(best_k, color="red", linestyle="--", label=f"Selected k={best_k}")
    axes[1].set_title("Bank Customer KMeans — Silhouette Score")
    axes[1].set_xlabel("Number of Clusters (k)")
    axes[1].set_ylabel("Silhouette Score")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def _plot_rfm_segments(rfm_df: pd.DataFrame, output_path: Path) -> None:
    """Save 2D RFM segment visualization (Recency vs Monetary, sized by Frequency)."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))

    for cluster_id, group in rfm_df.groupby("cluster"):
        label = group["segment"].iloc[0]
        ax.scatter(
            group["Recency"],
            np.log1p(group["Monetary"]),
            s=np.clip(group["Frequency"] * 12, 20, 200),
            alpha=0.7,
            label=f"C{cluster_id}: {label} (n={len(group)})",
        )

    ax.set_title("Online Retail RFM Customer Segments")
    ax.set_xlabel("Recency (Days Since Last Purchase)")
    ax.set_ylabel("log(1 + Monetary Spend)")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def _assign_rfm_labels(rfm_df: pd.DataFrame) -> dict[int, str]:
    """Map cluster IDs to human-readable business segment names by value rank."""
    summary = rfm_df.groupby("cluster")[["Recency", "Frequency", "Monetary"]].mean()
    # Higher Monetary + Frequency and lower Recency -> higher business value
    score = (
        summary["Monetary"].rank(pct=True)
        + summary["Frequency"].rank(pct=True)
        + (1.0 - summary["Recency"].rank(pct=True))
    )
    ordered = score.sort_values(ascending=False).index.tolist()
    palette = ["Champions", "Loyal Customers", "Potential Loyalists", "At-Risk", "Hibernating"]
    return {
        int(cid): palette[idx] if idx < len(palette) else f"Segment_{idx + 1}"
        for idx, cid in enumerate(ordered)
    }


def train_bank_clustering(
    *,
    mode: str | None = None,
    save_plot: bool = True,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Train KMeans on bank customer numeric features (unscaled baseline vs scaled tuned k)."""
    settings = get_settings()
    resolved_mode = mode or settings.data_mode
    seed = settings.random_seed

    df_clean = load_clean_bank_data(mode=resolved_mode)
    x_bank = get_bank_clustering_features(df_clean)

    # Baseline: unscaled KMeans (k=4) dominated by Balance/Salary magnitudes
    t0 = time.perf_counter()
    base_km = KMeans(n_clusters=4, n_init=10, random_state=seed)
    base_labels = base_km.fit_predict(x_bank)
    base_elapsed = time.perf_counter() - t0
    base_sil = float(silhouette_score(x_bank, base_labels, sample_size=min(2000, len(x_bank))))
    base_metrics = {
        "n_clusters": 4,
        "silhouette_score": round(base_sil, 4),
        "inertia": round(float(base_km.inertia_), 2),
    }
    log_experiment(
        data_mode=resolved_mode,
        task="clustering_bank",
        model_name="KMeans_Unscaled_k4",
        role="baseline",
        primary_metric_name="silhouette_score",
        primary_metric_value=base_metrics["silhouette_score"],
        metrics=base_metrics,
        train_time_sec=base_elapsed,
        notes="Unscaled baseline dominated by Balance/EstimatedSalary scale",
        experiments_dir=experiments_dir,
    )

    # Improved: StandardScaler + silhouette/elbow sweep k in [2..8]
    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(x_bank)

    k_values = list(range(2, 9))
    inertias: list[float] = []
    silhouettes: list[float] = []
    best_k = 3
    best_sil = -1.0

    t0 = time.perf_counter()
    for k in k_values:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(x_scaled)
        sil = float(
            silhouette_score(
                x_scaled,
                labels,
                sample_size=min(2000, len(x_scaled)),
                random_state=seed,
            )
        )
        inertias.append(float(km.inertia_))
        silhouettes.append(sil)
        if sil > best_sil:
            best_sil = sil
            best_k = k

    final_pipe = Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            ("kmeans", KMeans(n_clusters=best_k, n_init=20, random_state=seed)),
        ]
    )
    final_labels = final_pipe.fit_predict(x_bank)
    imp_elapsed = time.perf_counter() - t0

    final_sil = float(
        silhouette_score(
            final_pipe.named_steps["scaler"].transform(x_bank),
            final_labels,
            sample_size=min(2000, len(x_bank)),
            random_state=seed,
        )
    )
    imp_metrics = {
        "n_clusters": best_k,
        "silhouette_score": round(final_sil, 4),
        "inertia": round(float(final_pipe.named_steps["kmeans"].inertia_), 2),
    }
    log_experiment(
        data_mode=resolved_mode,
        task="clustering_bank",
        model_name=f"KMeans_Scaled_k{best_k}",
        role="improved",
        primary_metric_name="silhouette_score",
        primary_metric_value=imp_metrics["silhouette_score"],
        metrics=imp_metrics,
        train_time_sec=imp_elapsed,
        notes=f"Standardized features; best k={best_k} selected via silhouette sweep k=2..8",
        experiments_dir=experiments_dir,
    )

    if save_plot:
        _plot_bank_kmeans_selection(
            k_values,
            inertias,
            silhouettes,
            best_k,
            settings.figures_dir / "bank_kmeans_selection.png",
        )

    # Compute cluster profiles for interpretability in API responses
    profile_df = x_bank.copy()
    profile_df["cluster"] = final_labels
    cluster_profiles = (
        profile_df.groupby("cluster")[["Age", "Balance", "NumOfProducts", "IsActiveMember"]]
        .mean()
        .round(2)
        .to_dict(orient="index")
    )

    artifact = {
        "model_name": f"KMeans_Scaled_k{best_k}",
        "pipeline": final_pipe,
        "feature_columns": list(x_bank.columns),
        "cluster_profiles": {int(k): v for k, v in cluster_profiles.items()},
    }
    version, version_dir = save_versioned_artifact(
        task="clustering_bank",
        artifact=artifact,
        metrics=imp_metrics,
        metadata={
            "data_mode": resolved_mode,
            "k_sweep": {str(k): round(s, 4) for k, s in zip(k_values, silhouettes, strict=True)},
        },
        models_dir=models_dir,
    )

    return {
        "task": "clustering_bank",
        "version": version,
        "version_dir": str(version_dir),
        "best_k": best_k,
        "metrics": imp_metrics,
    }


def train_retail_rfm_clustering(
    *,
    mode: str | None = None,
    country: str | None = None,
    save_plot: bool = True,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Train RFM customer segmentation on cleaned Online Retail transactions."""
    settings = get_settings()
    resolved_mode = mode or settings.data_mode
    resolved_country = country if country is not None else settings.retail_default_country
    seed = settings.random_seed

    df_retail = load_clean_retail_data(mode=resolved_mode, country=resolved_country)
    rfm = build_rfm_table(df_retail)
    x_rfm_raw = rfm[["Recency", "Frequency", "Monetary"]].to_numpy(dtype=float)

    # Baseline: raw RFM KMeans (k=3) without log skew transform
    t0 = time.perf_counter()
    base_km = KMeans(n_clusters=3, n_init=10, random_state=seed)
    base_labels = base_km.fit_predict(x_rfm_raw)
    base_elapsed = time.perf_counter() - t0
    base_sil = float(silhouette_score(x_rfm_raw, base_labels))
    base_metrics = {
        "n_clusters": 3,
        "silhouette_score": round(base_sil, 4),
        "inertia": round(float(base_km.inertia_), 2),
    }
    log_experiment(
        data_mode=resolved_mode,
        task="clustering_rfm",
        model_name="RFM_Raw_KMeans_k3",
        role="baseline",
        primary_metric_name="silhouette_score",
        primary_metric_value=base_metrics["silhouette_score"],
        metrics=base_metrics,
        train_time_sec=base_elapsed,
        notes=f"Raw unscaled RFM on {resolved_country} ({len(rfm)} customers)",
        experiments_dir=experiments_dir,
    )

    # Improved: log1p(RFM) + StandardScaler + silhouette-tuned k in [3..6]
    t0 = time.perf_counter()
    x_rfm_log = np.log1p(np.clip(x_rfm_raw, 0.0, None))
    scaler = StandardScaler()
    x_rfm_scaled = scaler.fit_transform(x_rfm_log)

    best_k = 4
    best_sil = -1.0
    best_km: KMeans | None = None
    max_k = min(6, max(3, len(rfm) // 10))
    for k in range(3, max_k + 1):
        km = KMeans(n_clusters=k, n_init=20, random_state=seed)
        labels = km.fit_predict(x_rfm_scaled)
        sil = float(silhouette_score(x_rfm_scaled, labels))
        if sil > best_sil:
            best_sil = sil
            best_k = k
            best_km = km

    assert best_km is not None
    imp_elapsed = time.perf_counter() - t0
    rfm["cluster"] = best_km.predict(x_rfm_scaled)
    label_map = _assign_rfm_labels(rfm)
    rfm["segment"] = rfm["cluster"].map(label_map)

    imp_metrics = {
        "n_clusters": best_k,
        "silhouette_score": round(best_sil, 4),
        "inertia": round(float(best_km.inertia_), 2),
    }
    log_experiment(
        data_mode=resolved_mode,
        task="clustering_rfm",
        model_name=f"RFM_LogScaled_KMeans_k{best_k}",
        role="improved",
        primary_metric_name="silhouette_score",
        primary_metric_value=imp_metrics["silhouette_score"],
        metrics=imp_metrics,
        train_time_sec=imp_elapsed,
        notes=f"log1p + StandardScaler RFM on {resolved_country} ({len(rfm)} customers)",
        experiments_dir=experiments_dir,
    )

    if save_plot:
        _plot_rfm_segments(rfm, settings.figures_dir / "retail_rfm_segments.png")

    artifact = {
        "model_name": f"RFM_LogScaled_KMeans_k{best_k}",
        "scaler": scaler,
        "kmeans": best_km,
        "label_map": label_map,
        "country": resolved_country,
    }
    version, version_dir = save_versioned_artifact(
        task="clustering_rfm",
        artifact=artifact,
        metrics=imp_metrics,
        metadata={"data_mode": resolved_mode, "country": resolved_country},
        models_dir=models_dir,
    )

    return {
        "task": "clustering_rfm",
        "version": version,
        "version_dir": str(version_dir),
        "best_k": best_k,
        "metrics": imp_metrics,
    }


def train(
    *,
    mode: str | None = None,
    save_plot: bool = True,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Train both Bank KMeans and Retail RFM clustering tasks."""
    bank_res = train_bank_clustering(
        mode=mode,
        save_plot=save_plot,
        models_dir=models_dir,
        experiments_dir=experiments_dir,
    )
    rfm_res = train_retail_rfm_clustering(
        mode=mode,
        save_plot=save_plot,
        models_dir=models_dir,
        experiments_dir=experiments_dir,
    )
    return {"bank_clustering": bank_res, "rfm_clustering": rfm_res}


def predict(
    records: pd.DataFrame | list[dict[str, Any]],
    *,
    artifact: dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Assign bank customer cluster IDs using the latest trained KMeans pipeline."""
    if artifact is None:
        artifact, info = load_latest_artifact("clustering_bank", models_dir=models_dir)
        version = info["version"]
    else:
        version = artifact.get("version", "in_memory")

    df = pd.DataFrame(records) if isinstance(records, list) else records.copy()
    feature_cols = artifact.get("feature_columns", list(BANK_BASE_NUMERIC_COLS))
    x_input = df[feature_cols].astype(float)
    cluster_ids = artifact["pipeline"].predict(x_input)
    profiles = artifact.get("cluster_profiles", {})

    return [
        {
            "cluster_id": int(cid),
            "cluster_profile": profiles.get(int(cid), {}),
            "model_name": artifact["model_name"],
            "model_version": version,
        }
        for cid in cluster_ids
    ]

