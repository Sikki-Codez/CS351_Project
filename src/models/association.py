"""Task 6: Association Rules on Daily Market/Sector Events (Apriori vs FP-Growth)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.models.registry import save_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _build_event_basket(stocks_df: pd.DataFrame, index_df: pd.DataFrame) -> pd.DataFrame:
    """Build daily binary event matrix (market/sector moves, volume spikes, lead-lag)."""
    idx = index_df.sort_values("date").copy()
    idx["mkt_ret"] = idx["close"].pct_change()
    idx["next_mkt_ret"] = idx["mkt_ret"].shift(-1)

    stk = stocks_df.sort_values(["symbol", "date"]).copy()
    stk["ret"] = stk.groupby("symbol")["close"].pct_change()
    if "is_extreme_jump" in stk.columns:
        stk.loc[stk["is_extreme_jump"].astype(bool), "ret"] = np.nan

    stk["vol_ma20"] = stk.groupby("symbol")["volume"].transform(lambda s: s.rolling(20).mean())
    stk["vol_spike"] = stk["volume"] > (1.8 * stk["vol_ma20"])

    # Aggregate to top 6 sectors by constituent count for clean interpretable events
    if "sector_name" in stk.columns:
        top_sectors = (
            stk.groupby("sector_name")["symbol"]
            .nunique()
            .sort_values(ascending=False)
            .head(6)
            .index.tolist()
        )
    else:
        top_sectors = []

    sec_rets = (
        stk[stk["sector_name"].isin(top_sectors)]
        .groupby(["date", "sector_name"])["ret"]
        .mean()
        .unstack("sector_name")
    )
    vol_breadth = stk.groupby("date")["vol_spike"].mean()

    basket = pd.DataFrame(index=idx["date"])
    idx_s = idx.set_index("date")
    basket["MKT_UP_1PCT"] = idx_s["mkt_ret"] > 0.01
    basket["MKT_DOWN_1PCT"] = idx_s["mkt_ret"] < -0.01
    basket["NEXT_MKT_UP"] = idx_s["next_mkt_ret"] > 0.005
    basket["NEXT_MKT_DOWN"] = idx_s["next_mkt_ret"] < -0.005
    basket["HIGH_VOL_BREADTH"] = vol_breadth.reindex(basket.index) > 0.25

    for sec in sec_rets.columns:
        short = "".join(w[:4] for w in sec.split()[:2]).upper()
        s = sec_rets[sec].reindex(basket.index)
        basket[f"SEC_{short}_UP"] = s > 0.015
        basket[f"SEC_{short}_DOWN"] = s < -0.015

    # Align to overlap dates where sector data exists
    valid_dates = sec_rets.dropna(how="all").index
    basket = basket.loc[basket.index.isin(valid_dates)].fillna(False).astype(bool)
    return basket


def _canonical_rule_keys(rules_df: pd.DataFrame) -> set[tuple[frozenset[str], frozenset[str]]]:
    if rules_df.empty:
        return set()
    return set(zip(rules_df["antecedents"], rules_df["consequents"], strict=True))


def train(
    stocks_df: pd.DataFrame,
    index_df: pd.DataFrame,
    mode: str = "full",
    min_support: float = 0.04,
    min_confidence: float = 0.45,
    models_dir: Path | None = None,
    results_csv: Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Run Apriori vs FP-Growth with identical parameters, verify equivalence, and compare speed."""
    basket = _build_event_basket(stocks_df, index_df)

    t0 = time.perf_counter()
    freq_ap = apriori(basket, min_support=min_support, use_colnames=True, max_len=3)
    rules_ap = (
        association_rules(freq_ap, metric="confidence", min_threshold=min_confidence)
        if not freq_ap.empty
        else pd.DataFrame()
    )
    ap_ms = (time.perf_counter() - t0) * 1000.0

    t1 = time.perf_counter()
    freq_fp = fpgrowth(basket, min_support=min_support, use_colnames=True, max_len=3)
    rules_fp = (
        association_rules(freq_fp, metric="confidence", min_threshold=min_confidence)
        if not freq_fp.empty
        else pd.DataFrame()
    )
    fp_ms = (time.perf_counter() - t1) * 1000.0

    # Strict equivalence assertion: identical parameters must yield identical rule sets!
    ap_keys = _canonical_rule_keys(rules_ap)
    fp_keys = _canonical_rule_keys(rules_fp)
    if ap_keys != fp_keys:
        raise AssertionError(
            f"Apriori ({len(ap_keys)}) and FP-Growth ({len(fp_keys)}) rule sets diverged!"
        )

    def _serialize_rules(df: pd.DataFrame, limit: int = 30) -> list[dict[str, Any]]:
        if df.empty:
            return []
        top = df.sort_values(["lift", "confidence"], ascending=False).head(limit)
        return [
            {
                "antecedents": sorted(list(r["antecedents"])),
                "consequents": sorted(list(r["consequents"])),
                "support": round(float(r["support"]), 4),
                "confidence": round(float(r["confidence"]), 4),
                "lift": round(float(r["lift"]), 4),
            }
            for _, r in top.iterrows()
        ]

    all_rules = _serialize_rules(rules_fp, limit=50)
    lead_lag_rules = [
        r
        for r in all_rules
        if any(c.startswith("NEXT_MKT_") for c in r["consequents"])
        and not any(a.startswith("NEXT_MKT_") for a in r["antecedents"])
    ]
    top_lift = all_rules[0]["lift"] if all_rules else 0.0

    log_experiment(
        task="association_rules",
        model_name="Apriori",
        variant="baseline",
        mode=mode,
        primary_metric="runtime_ms",
        primary_value=ap_ms,
        details={"n_rules": len(rules_ap), "top_lift": top_lift, "min_support": min_support},
        results_csv=results_csv,
    )
    log_experiment(
        task="association_rules",
        model_name="FP-Growth",
        variant="improved",
        mode=mode,
        primary_metric="runtime_ms",
        primary_value=fp_ms,
        details={
            "n_rules": len(rules_fp),
            "identical_to_apriori": True,
            "top_lift": top_lift,
            "lead_lag_rules_count": len(lead_lag_rules),
        },
        results_csv=results_csv,
    )

    if save_plots:
        fig_dir = get_settings().docs_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
        axes[0].bar(["Apriori", "FP-Growth"], [ap_ms, fp_ms], color=["#e67e22", "#27ae60"])
        axes[0].set_title(f"Runtime Comparison (Identical {len(rules_fp)} Rules)")
        axes[0].set_ylabel("Runtime (ms)")

        top10 = all_rules[:10]
        if top10:
            labels = [
                f"{'+'.join(r['antecedents'])} -> {'+'.join(r['consequents'])}" for r in top10
            ]
            lifts = [r["lift"] for r in top10]
            axes[1].barh(labels[::-1], lifts[::-1], color="#2980b9")
            axes[1].set_title("Top 10 Association Rules by Lift")
            axes[1].set_xlabel("Lift")
            axes[1].tick_params(axis="y", labelsize=7)
        plt.tight_layout()
        fig.savefig(fig_dir / "association_rules_comparison.png", dpi=150)
        plt.close(fig)

    artifact = {
        "rules": all_rules,
        "lead_lag_rules": lead_lag_rules,
        "parameters": {"min_support": min_support, "min_confidence": min_confidence},
    }
    metrics = {
        "n_days": len(basket),
        "n_events": basket.shape[1],
        "n_rules": len(rules_fp),
        "apriori_runtime_ms": round(ap_ms, 2),
        "fpgrowth_runtime_ms": round(fp_ms, 2),
        "rules_identical": True,
        "lead_lag_rules_count": len(lead_lag_rules),
        "max_lift": top_lift,
    }
    metadata = {"mode": mode, "min_support": min_support, "min_confidence": min_confidence}
    version_dir = save_model_artifact(
        "association", artifact, metrics, metadata, models_dir=models_dir
    )
    return {"version_dir": str(version_dir), "metrics": metrics}


def predict(
    artifact: dict[str, Any], limit: int = 20, lead_lag_only: bool = False
) -> list[dict[str, Any]]:
    """Return top discovered market/sector association rules."""
    src = artifact["lead_lag_rules"] if lead_lag_only else artifact["rules"]
    return src[:limit]
