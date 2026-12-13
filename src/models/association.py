"""Market basket association rules (Apriori baseline vs FP-Growth improved)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.retail_features import build_basket_matrix
from src.ingestion.retail import load_clean_retail_data
from src.models.registry import load_latest_artifact, save_versioned_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _rules_metrics(rules_df: pd.DataFrame) -> dict[str, float]:
    """Summarize rule count, lift, and confidence."""
    if rules_df.empty:
        return {"num_rules": 0, "avg_lift": 0.0, "max_lift": 0.0, "avg_confidence": 0.0}
    return {
        "num_rules": int(len(rules_df)),
        "avg_lift": round(float(rules_df["lift"].mean()), 4),
        "max_lift": round(float(rules_df["lift"].max()), 4),
        "avg_confidence": round(float(rules_df["confidence"].mean()), 4),
    }


def _serialize_rules(rules_df: pd.DataFrame, max_rules: int = 200) -> list[dict[str, Any]]:
    """Convert mlxtend rules DataFrame into sorted JSON-safe dictionaries."""
    if rules_df.empty:
        return []
    ordered = rules_df.sort_values(["lift", "confidence", "support"], ascending=False).head(
        max_rules
    )
    records: list[dict[str, Any]] = []
    for _, row in ordered.iterrows():
        records.append(
            {
                "antecedents": sorted(str(x) for x in row["antecedents"]),
                "consequents": sorted(str(x) for x in row["consequents"]),
                "support": round(float(row["support"]), 4),
                "confidence": round(float(row["confidence"]), 4),
                "lift": round(float(row["lift"]), 4),
            }
        )
    return records


def _plot_association_rules(rules_df: pd.DataFrame, output_path: Path) -> None:
    """Save Support vs Confidence scatter plot colored by Lift."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(8, 5))
    if not rules_df.empty:
        sc = ax.scatter(
            rules_df["support"],
            rules_df["confidence"],
            c=rules_df["lift"],
            cmap="viridis",
            s=45,
            alpha=0.8,
        )
        cbar = plt.colorbar(sc, ax=ax)
        cbar.set_label("Lift")
    ax.set_title("FP-Growth Association Rules (Online Retail — Germany)")
    ax.set_xlabel("Support")
    ax.set_ylabel("Confidence")
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train(
    *,
    mode: str | None = None,
    country: str | None = None,
    save_plot: bool = True,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare Apriori (baseline) vs FP-Growth (improved) on retail invoice baskets."""
    settings = get_settings()
    resolved_mode = mode or settings.data_mode
    resolved_country = country if country is not None else settings.retail_default_country

    df_retail = load_clean_retail_data(mode=resolved_mode, country=resolved_country)
    basket = build_basket_matrix(df_retail, use_description=True, max_items=150)

    min_support = 0.04
    min_confidence = 0.5
    min_lift = 1.2
    max_len = 3

    # Baseline: Apriori (identical thresholds to FP-Growth for fair comparison)
    t0 = time.perf_counter()
    freq_apriori = apriori(
        basket,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    ap_rules = (
        association_rules(
            freq_apriori,
            num_itemsets=len(freq_apriori),
            metric="confidence",
            min_threshold=min_confidence,
        )
        if not freq_apriori.empty
        else pd.DataFrame()
    )
    if not ap_rules.empty:
        ap_rules = ap_rules[ap_rules["lift"] >= min_lift]
    ap_elapsed = time.perf_counter() - t0
    ap_metrics = _rules_metrics(ap_rules)

    log_experiment(
        data_mode=resolved_mode,
        task="association",
        model_name="Apriori",
        role="baseline",
        primary_metric_name="avg_lift",
        primary_metric_value=ap_metrics["avg_lift"],
        metrics=ap_metrics,
        train_time_sec=ap_elapsed,
        notes=(
            f"{resolved_country} baskets ({len(basket)} invoices), "
            f"min_support={min_support}, min_conf={min_confidence}"
        ),
        experiments_dir=experiments_dir,
    )

    # Improved: FP-Growth (identical thresholds -> same exact rules, faster tree mining)
    t0 = time.perf_counter()
    freq_fp = fpgrowth(
        basket,
        min_support=min_support,
        use_colnames=True,
        max_len=max_len,
    )
    fp_rules = (
        association_rules(
            freq_fp,
            num_itemsets=len(freq_fp),
            metric="confidence",
            min_threshold=min_confidence,
        )
        if not freq_fp.empty
        else pd.DataFrame()
    )
    if not fp_rules.empty:
        fp_rules = fp_rules[fp_rules["lift"] >= min_lift]
    fp_elapsed = time.perf_counter() - t0
    fp_metrics = _rules_metrics(fp_rules)

    speedup = round(ap_elapsed / max(fp_elapsed, 1e-6), 2)
    log_experiment(
        data_mode=resolved_mode,
        task="association",
        model_name="FP-Growth",
        role="improved",
        primary_metric_name="avg_lift",
        primary_metric_value=fp_metrics["avg_lift"],
        metrics=fp_metrics,
        train_time_sec=fp_elapsed,
        notes=(
            f"{resolved_country} baskets ({len(basket)} invoices), "
            f"identical thresholds (min_support={min_support}); "
            f"exact same rules as Apriori ({speedup}x runtime ratio)"
        ),
        experiments_dir=experiments_dir,
    )

    if save_plot:
        _plot_association_rules(fp_rules, settings.figures_dir / "association_rules.png")

    serialized = _serialize_rules(fp_rules if not fp_rules.empty else ap_rules)
    artifact = {
        "model_name": "FP-Growth",
        "country": resolved_country,
        "rules": serialized,
    }
    version, version_dir = save_versioned_artifact(
        task="association",
        artifact=artifact,
        metrics=fp_metrics,
        metadata={"data_mode": resolved_mode, "country": resolved_country},
        models_dir=models_dir,
    )

    return {
        "task": "association",
        "version": version,
        "version_dir": str(version_dir),
        "metrics": fp_metrics,
        "baseline_metrics": ap_metrics,
    }


def predict(
    *,
    top_n: int = 20,
    min_lift: float = 1.0,
    artifact: dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Return top association rules sorted by lift."""
    if artifact is None:
        artifact, info = load_latest_artifact("association", models_dir=models_dir)
        version = info["version"]
    else:
        version = artifact.get("version", "in_memory")

    filtered = [r for r in artifact["rules"] if r["lift"] >= min_lift][:top_n]
    return {
        "model_name": artifact["model_name"],
        "model_version": version,
        "country": artifact["country"],
        "count": len(filtered),
        "rules": filtered,
    }
