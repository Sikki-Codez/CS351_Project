"""Task 7: Content-Based Stock Recommender (Item-Similarity & Risk-Profile Matching).

Note: No user-interaction click/portfolio history exists in public PSX data, so AlphaFlow
implements a content-based / item-similarity recommender combining return-correlation
similarity and standardized risk/return/sector feature similarity.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler

from src.evaluation.experiment_logger import log_experiment
from src.ingestion.validation import filter_liquid_universe
from src.models.registry import save_model_artifact


def _offline_same_sector_precision_at_k(
    sim_matrix: pd.DataFrame,
    sector_map: dict[str, str],
    k: int = 5,
) -> float:
    """Offline evaluation metric: fraction of top-K similar stocks sharing the same sector."""
    precisions: list[float] = []
    for sym in sim_matrix.index:
        sec = sector_map.get(sym, "UNKNOWN")
        if sec == "UNKNOWN":
            continue
        peers = sim_matrix.loc[sym].drop(sym).sort_values(ascending=False).head(k).index
        hits = sum(1 for p in peers if sector_map.get(p) == sec)
        precisions.append(hits / max(1, len(peers)))
    return float(np.mean(precisions)) if precisions else 0.0


def train(
    stocks_df: pd.DataFrame,
    mode: str = "full",
    models_dir: Path | None = None,
    results_csv: Path | None = None,
) -> dict[str, Any]:
    """Build hybrid item-similarity matrix (return correlation + risk/return/sector features)."""
    min_days = 500 if mode == "full" else 250
    min_vol = 50_000.0 if mode == "full" else 10_000.0
    liquid_df, _ = filter_liquid_universe(stocks_df, min_days=min_days, min_mean_volume=min_vol)

    work = liquid_df.sort_values(["symbol", "date"]).copy()
    work["ret"] = work.groupby("symbol")["close"].pct_change()
    if "is_extreme_jump" in work.columns:
        work.loc[work["is_extreme_jump"].astype(bool), "ret"] = np.nan

    ret_mat = work.pivot_table(index="date", columns="symbol", values="ret")
    symbols = sorted(ret_mat.columns.tolist())
    ret_mat = ret_mat[symbols]

    # 1. Return correlation similarity (mapped from [-1, 1] -> [0, 1])
    corr_sim = ((ret_mat.corr().fillna(0.0) + 1.0) / 2.0).clip(0.0, 1.0)

    # 2. Content features (annualized return, volatility, Sharpe, log volume)
    profiles = []
    sector_map: dict[str, str] = {}
    for sym in symbols:
        sub = work[work["symbol"] == sym]
        r = sub["ret"].dropna()
        ann_ret = float(r.mean() * 252.0)
        ann_vol = float(r.std() * np.sqrt(252.0))
        sharpe = ann_ret / ann_vol if ann_vol > 0 else 0.0
        sec = str(sub["sector_name"].iloc[-1]) if "sector_name" in sub.columns else "UNKNOWN"
        sector_map[sym] = sec
        profiles.append(
            {
                "symbol": sym,
                "sector_name": sec,
                "ann_return": ann_ret,
                "ann_volatility": ann_vol,
                "sharpe_proxy": sharpe,
                "log_avg_volume": float(np.log1p(sub["volume"].mean())),
            }
        )
    prof_df = pd.DataFrame(profiles).set_index("symbol")

    num_cols = ["ann_return", "ann_volatility", "sharpe_proxy", "log_avg_volume"]
    X_num = StandardScaler().fit_transform(prof_df[num_cols])
    feat_sim_arr = (cosine_similarity(X_num) + 1.0) / 2.0
    feat_sim = pd.DataFrame(feat_sim_arr, index=symbols, columns=symbols)

    # Baseline: numeric features only vs Improved: hybrid 0.65 correlation + 0.35 features
    hybrid_sim = 0.65 * corr_sim + 0.35 * feat_sim

    k_eval = min(5, max(1, len(symbols) - 1))
    base_p5 = _offline_same_sector_precision_at_k(feat_sim, sector_map, k=k_eval)
    hyb_p5 = _offline_same_sector_precision_at_k(hybrid_sim, sector_map, k=k_eval)

    log_experiment(
        task="recommendation_content_based",
        model_name="FeatureCosineOnly",
        variant="baseline",
        mode=mode,
        primary_metric=f"same_sector_precision@{k_eval}",
        primary_value=base_p5,
        details={"n_symbols": len(symbols), "type": "content-based (no user interaction data)"},
        results_csv=results_csv,
    )
    log_experiment(
        task="recommendation_content_based",
        model_name="HybridCorrFeatureSim",
        variant="improved",
        mode=mode,
        primary_metric=f"same_sector_precision@{k_eval}",
        primary_value=hyb_p5,
        details={"n_symbols": len(symbols), "weights": {"corr": 0.65, "features": 0.35}},
        results_csv=results_csv,
    )

    artifact = {
        "symbols": symbols,
        "similarity_matrix": hybrid_sim.to_dict(),
        "correlation_matrix": ret_mat.corr().fillna(0.0).to_dict(),
        "profiles": prof_df.reset_index().to_dict(orient="records"),
    }
    metrics = {
        "n_symbols": len(symbols),
        f"baseline_same_sector_precision@{k_eval}": round(base_p5, 4),
        f"hybrid_same_sector_precision@{k_eval}": round(hyb_p5, 4),
    }
    metadata = {
        "mode": mode,
        "method": "content-based item-similarity (no user interaction data)",
        "n_symbols": len(symbols),
    }
    version_dir = save_model_artifact(
        "recommendation", artifact, metrics, metadata, models_dir=models_dir
    )
    return {"version_dir": str(version_dir), "metrics": metrics}


def predict(artifact: dict[str, Any], symbol: str, top_n: int = 5) -> list[dict[str, Any]]:
    """Return top-N stocks most similar to `symbol`."""
    sym = symbol.upper().strip()
    sim_df = pd.DataFrame(artifact["similarity_matrix"])
    if sym not in sim_df.index:
        raise KeyError(f"Symbol '{sym}' not found in recommender universe")
    prof_map = {p["symbol"]: p for p in artifact["profiles"]}
    peers = sim_df.loc[sym].drop(sym).sort_values(ascending=False).head(top_n)
    return [
        {
            "symbol": p,
            "similarity_score": round(float(score), 4),
            "sector_name": prof_map[p]["sector_name"],
            "ann_volatility": round(float(prof_map[p]["ann_volatility"]), 4),
        }
        for p, score in peers.items()
    ]


def recommend_for_profile(
    artifact: dict[str, Any],
    risk_profile: str = "moderate",
    holdings: list[str] | None = None,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Recommend stocks matching a risk profile ('conservative'|'moderate'|'aggressive')
    while favoring diversification away from existing holdings."""
    prof_df = pd.DataFrame(artifact["profiles"])
    corr_df = pd.DataFrame(artifact["correlation_matrix"])
    held = {h.upper().strip() for h in (holdings or [])}
    candidates = prof_df[~prof_df["symbol"].isin(held)].copy()

    vol_q33 = candidates["ann_volatility"].quantile(0.33)
    vol_q66 = candidates["ann_volatility"].quantile(0.66)
    rp = risk_profile.lower().strip()

    if rp == "conservative":
        candidates["risk_fit"] = 1.0 - (
            candidates["ann_volatility"] / (candidates["ann_volatility"].max() + 1e-6)
        )
    elif rp == "aggressive":
        candidates["risk_fit"] = (
            candidates["ann_return"].rank(pct=True) * 0.6
            + candidates["sharpe_proxy"].rank(pct=True) * 0.4
        )
    else:
        target_vol = 0.5 * (vol_q33 + vol_q66)
        candidates["risk_fit"] = (
            1.0
            - (candidates["ann_volatility"] - target_vol).abs().rank(pct=True) * 0.5
            + candidates["sharpe_proxy"].rank(pct=True) * 0.5
        )

    # Diversification bonus: lower average correlation with existing holdings
    valid_held = [h for h in held if h in corr_df.columns]
    if valid_held:
        avg_corr = corr_df.loc[candidates["symbol"], valid_held].mean(axis=1).to_numpy()
        candidates["div_bonus"] = 1.0 - np.clip(avg_corr, 0.0, 1.0)
    else:
        candidates["div_bonus"] = 0.5

    candidates["score"] = 0.7 * candidates["risk_fit"] + 0.3 * candidates["div_bonus"]
    top = candidates.sort_values("score", ascending=False).head(top_n)
    return [
        {
            "symbol": r["symbol"],
            "sector_name": r["sector_name"],
            "score": round(float(r["score"]), 4),
            "ann_return": round(float(r["ann_return"]), 4),
            "ann_volatility": round(float(r["ann_volatility"]), 4),
            "sharpe_proxy": round(float(r["sharpe_proxy"]), 4),
        }
        for _, r in top.iterrows()
    ]
