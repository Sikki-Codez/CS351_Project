"""Task 4: Stock Risk/Return Clustering (KMeans) & Market Volatility Regimes (GMM vs KMeans)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.ingestion.validation import filter_liquid_universe
from src.models.registry import save_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _build_stock_profiles(stocks_df: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    """Compute per-stock risk, return, market-correlation, and liquidity profile features."""
    idx = index_df.sort_values("date").copy()
    idx["mkt_ret"] = idx["close"].pct_change()
    mkt_series = idx.set_index("date")["mkt_ret"]

    rows: list[dict[str, Any]] = []
    for sym, grp in stocks_df.sort_values(["symbol", "date"]).groupby("symbol"):
        g = grp.copy()
        if "is_extreme_jump" in g.columns:
            rets = g["close"].pct_change().where(~g["is_extreme_jump"].astype(bool))
        else:
            rets = g["close"].pct_change()
        rets = rets.dropna()
        if len(rets) < 60:
            continue
        aligned = pd.concat([rets.set_axis(g.loc[rets.index, "date"]), mkt_series], axis=1).dropna()
        corr = float(aligned.iloc[:, 0].corr(aligned.iloc[:, 1])) if len(aligned) > 30 else 0.0
        ann_ret = float(rets.mean() * 252.0)
        ann_vol = float(rets.std() * np.sqrt(252.0))
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        cum = (1.0 + rets).cumprod()
        max_dd = float((cum / cum.cummax() - 1.0).min())
        rows.append(
            {
                "symbol": sym,
                "sector_name": str(g["sector_name"].iloc[-1])
                if "sector_name" in g.columns
                else "UNKNOWN",
                "ann_return": ann_ret,
                "ann_volatility": ann_vol,
                "sharpe_proxy": sharpe,
                "mkt_correlation": corr,
                "max_drawdown": max_dd,
                "log_avg_volume": float(np.log1p(g["volume"].mean())),
            }
        )
    return pd.DataFrame(rows)


def train(
    stocks_df: pd.DataFrame,
    index_df: pd.DataFrame,
    mode: str = "full",
    models_dir: Path | None = None,
    results_csv: Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Train KMeans stock segmentation (elbow + silhouette) and market volatility regimes."""
    min_days = 500 if mode == "full" else 250
    min_vol = 50_000.0 if mode == "full" else 10_000.0
    liquid_df, _ = filter_liquid_universe(stocks_df, min_days=min_days, min_mean_volume=min_vol)

    profiles = _build_stock_profiles(liquid_df, index_df)
    feat_cols = [
        "ann_return",
        "ann_volatility",
        "sharpe_proxy",
        "mkt_correlation",
        "max_drawdown",
        "log_avg_volume",
    ]
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(profiles[feat_cols])

    max_k = min(6, len(profiles) - 1)
    k_candidates = list(range(2, max_k + 1))
    inertias: dict[int, float] = {}
    silhouettes: dict[int, float] = {}
    models_by_k: dict[int, KMeans] = {}

    for k in k_candidates:
        km = KMeans(n_clusters=k, n_init=20, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias[k] = round(float(km.inertia_), 3)
        silhouettes[k] = round(float(silhouette_score(X_scaled, labels)), 4)
        models_by_k[k] = km

    baseline_k = 2
    best_k = max(k_candidates, key=lambda k: silhouettes[k])
    best_km = models_by_k[best_k]
    profiles["cluster_id"] = best_km.predict(X_scaled)

    # Human-readable cluster labels ordered by average annualized volatility
    vol_rank = profiles.groupby("cluster_id")["ann_volatility"].mean().sort_values().index.tolist()
    tier_names = [
        "Low-Vol Defensive",
        "Moderate Core",
        "Balanced Growth",
        "High-Beta Cyclical",
        "High-Vol Speculative",
        "Extreme-Vol",
    ]
    label_map = {cid: tier_names[i] for i, cid in enumerate(vol_rank)}
    profiles["cluster_label"] = profiles["cluster_id"].map(label_map)

    log_experiment(
        task="clustering_stocks",
        model_name=f"KMeans(k={baseline_k})",
        variant="baseline",
        mode=mode,
        primary_metric="silhouette",
        primary_value=silhouettes[baseline_k],
        details={"k": baseline_k, "inertia": inertias[baseline_k]},
        results_csv=results_csv,
    )
    log_experiment(
        task="clustering_stocks",
        model_name=f"KMeans(k={best_k})",
        variant="improved",
        mode=mode,
        primary_metric="silhouette",
        primary_value=silhouettes[best_k],
        details={"best_k": best_k, "inertias": inertias, "silhouettes": silhouettes},
        results_csv=results_csv,
    )

    # Part B: Market Volatility Regimes on KSE-100 index (KMeans baseline vs GMM)
    idx = index_df.sort_values("date").copy()
    idx["ret"] = idx["close"].pct_change()
    idx["vol_20d"] = idx["ret"].rolling(20).std() * np.sqrt(252.0)
    idx["ret_20d"] = idx["close"].pct_change(20)
    idx = idx.dropna(subset=["vol_20d", "ret_20d"]).reset_index(drop=True)

    reg_scaler = StandardScaler()
    X_reg = reg_scaler.fit_transform(idx[["vol_20d", "ret_20d"]])

    km_reg = KMeans(n_clusters=3, n_init=20, random_state=42)
    km_reg_labels = km_reg.fit_predict(X_reg)
    km_reg_sil = round(float(silhouette_score(X_reg, km_reg_labels)), 4)

    gmm_reg = GaussianMixture(n_components=3, covariance_type="full", random_state=42)
    gmm_labels = gmm_reg.fit_predict(X_reg)
    gmm_sil = round(float(silhouette_score(X_reg, gmm_labels)), 4)

    idx["regime_id"] = gmm_labels
    reg_order = idx.groupby("regime_id")["vol_20d"].mean().sort_values().index.tolist()
    reg_names = {
        reg_order[0]: "Low-Volatility Calm",
        reg_order[1]: "Normal Market",
        reg_order[2]: "High-Volatility Stress",
    }
    idx["regime_label"] = idx["regime_id"].map(reg_names)

    log_experiment(
        task="clustering_market_regimes",
        model_name="KMeans(k=3)",
        variant="baseline",
        mode=mode,
        primary_metric="silhouette",
        primary_value=km_reg_sil,
        details={"silhouette": km_reg_sil},
        results_csv=results_csv,
    )
    log_experiment(
        task="clustering_market_regimes",
        model_name="GaussianMixture(k=3)",
        variant="improved",
        mode=mode,
        primary_metric="silhouette",
        primary_value=gmm_sil,
        details={"silhouette": gmm_sil, "bic": round(float(gmm_reg.bic(X_reg)), 2)},
        results_csv=results_csv,
    )

    if save_plots:
        fig_dir = get_settings().docs_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)

        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
        axes[0].plot(
            k_candidates, [silhouettes[k] for k in k_candidates], marker="o", color="#2e86c1"
        )
        axes[0].set_title("KMeans Silhouette Score by K")
        axes[0].set_xlabel("Number of Clusters (K)")
        axes[0].set_ylabel("Silhouette Score")

        for label, grp in profiles.groupby("cluster_label"):
            axes[1].scatter(
                grp["ann_volatility"],
                grp["ann_return"],
                label=f"{label} (n={len(grp)})",
                alpha=0.8,
                s=55,
            )
        axes[1].set_title(f"KSE-100 Stock Risk-Return Clusters (K={best_k})")
        axes[1].set_xlabel("Annualized Volatility")
        axes[1].set_ylabel("Annualized Return")
        axes[1].legend(fontsize=8)
        plt.tight_layout()
        fig.savefig(fig_dir / "clustering_stock_segments.png", dpi=150)
        plt.close(fig)

        fig2, ax2 = plt.subplots(figsize=(11, 4.5))
        colors = {
            "Low-Volatility Calm": "#27ae60",
            "Normal Market": "#2980b9",
            "High-Volatility Stress": "#c0392b",
        }
        for rlabel, grp in idx.groupby("regime_label"):
            ax2.scatter(
                grp["date"], grp["vol_20d"], s=6, label=rlabel, color=colors[rlabel], alpha=0.7
            )
        ax2.set_title("KSE-100 Market Volatility Regimes (GMM, 3 States)")
        ax2.set_ylabel("20-Day Annualized Volatility")
        ax2.set_xlabel("Date")
        ax2.legend()
        plt.tight_layout()
        fig2.savefig(fig_dir / "clustering_market_regimes.png", dpi=150)
        plt.close(fig2)

    artifact = {
        "stock_kmeans": best_km,
        "stock_scaler": scaler,
        "stock_feature_columns": feat_cols,
        "stock_profiles": profiles.to_dict(orient="records"),
        "stock_lookup": profiles.set_index("symbol").to_dict(orient="index"),
        "regime_gmm": gmm_reg,
        "regime_scaler": reg_scaler,
        "latest_market_regime": str(idx["regime_label"].iloc[-1]),
        "latest_market_vol_20d": round(float(idx["vol_20d"].iloc[-1]), 4),
    }
    metrics = {
        "stock_best_k": best_k,
        "stock_silhouette": silhouettes[best_k],
        "stock_baseline_k2_silhouette": silhouettes[baseline_k],
        "regime_kmeans_silhouette": km_reg_sil,
        "regime_gmm_silhouette": gmm_sil,
    }
    metadata = {
        "mode": mode,
        "n_stocks_clustered": len(profiles),
        "best_k": best_k,
        "latest_market_regime": str(idx["regime_label"].iloc[-1]),
    }
    version_dir = save_model_artifact(
        "clustering", artifact, metrics, metadata, models_dir=models_dir
    )
    return {"version_dir": str(version_dir), "metrics": metrics}


def predict(artifact: dict[str, Any], symbol: str) -> dict[str, Any]:
    """Return cluster segment and risk/return profile for a stock plus current market regime."""
    sym = symbol.upper().strip()
    lookup = artifact["stock_lookup"]
    if sym not in lookup:
        raise KeyError(f"Symbol '{sym}' not found in clustered liquid KSE-100 universe")
    info = lookup[sym]
    return {
        "symbol": sym,
        "sector_name": info["sector_name"],
        "cluster_id": int(info["cluster_id"]),
        "cluster_label": info["cluster_label"],
        "ann_return": round(float(info["ann_return"]), 4),
        "ann_volatility": round(float(info["ann_volatility"]), 4),
        "mkt_correlation": round(float(info["mkt_correlation"]), 4),
        "current_market_regime": artifact["latest_market_regime"],
    }
