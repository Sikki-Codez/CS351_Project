"""Item-based collaborative filtering recommender vs popularity baseline.

Evaluates top-N recommendation quality via chronological leave-last-invoice-out
holdout per repeat customer (precision@5, recall@5, hit_rate@5, hit_rate@10).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.retail_features import build_customer_item_matrix, filter_product_lines
from src.ingestion.retail import load_clean_retail_data
from src.models.registry import load_latest_artifact, save_versioned_artifact


def _split_leave_last_invoice(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, set[str]]]:
    """Hold out each repeat customer's final invoice for offline evaluation."""
    inv_dates = (
        df.groupby(["CustomerID", "InvoiceNo"])["InvoiceDate"]
        .max()
        .reset_index()
        .sort_values(["CustomerID", "InvoiceDate"])
    )
    invoice_counts = inv_dates.groupby("CustomerID")["InvoiceNo"].nunique()
    repeat_customers = set(invoice_counts[invoice_counts >= 2].index)

    last_invoices = (
        inv_dates[inv_dates["CustomerID"].isin(repeat_customers)]
        .groupby("CustomerID")
        .tail(1)
    )
    holdout_keys = set(zip(last_invoices["CustomerID"], last_invoices["InvoiceNo"], strict=True))

    row_keys = list(zip(df["CustomerID"], df["InvoiceNo"], strict=True))
    is_holdout = pd.Series([k in holdout_keys for k in row_keys], index=df.index)

    train_df = df.loc[~is_holdout].copy()
    test_df = df.loc[is_holdout].copy()

    ground_truth: dict[str, set[str]] = (
        test_df.groupby("CustomerID")["StockCode"].apply(set).to_dict()
    )
    return train_df, ground_truth


def _fit_item_similarity(user_item: pd.DataFrame) -> pd.DataFrame:
    """Compute item-by-item cosine similarity on log1p-scaled purchase matrix."""
    values = np.log1p(user_item.to_numpy(dtype=float))
    # Transpose to (n_items, n_users) so cosine similarity is item x item
    sim = cosine_similarity(values.T)
    np.fill_diagonal(sim, 0.0)
    return pd.DataFrame(sim, index=user_item.columns, columns=user_item.columns)


def _recommend_popularity(
    customer_id: str,
    user_item: pd.DataFrame,
    popular_items: list[str],
    top_n: int,
) -> list[str]:
    """Recommend most popular unseen products."""
    bought: set[str] = set()
    if customer_id in user_item.index:
        row = user_item.loc[customer_id]
        bought = set(row[row > 0].index)
    return [item for item in popular_items if item not in bought][:top_n]


def _recommend_item_cf(
    customer_id: str,
    user_item: pd.DataFrame,
    item_sim: pd.DataFrame,
    popular_items: list[str],
    top_n: int,
) -> list[tuple[str, float]]:
    """Score unseen items by similarity-weighted sum over customer's history."""
    if customer_id not in user_item.index:
        return [(code, 0.0) for code in popular_items[:top_n]]

    user_vec = np.log1p(user_item.loc[customer_id].to_numpy(dtype=float))
    bought_mask = user_vec > 0
    if not bought_mask.any():
        return [(code, 0.0) for code in popular_items[:top_n]]

    scores = item_sim.to_numpy(dtype=float) @ user_vec
    scores[bought_mask] = -1.0

    top_indices = np.argsort(scores)[::-1][:top_n]
    recs: list[tuple[str, float]] = []
    for idx in top_indices:
        if scores[idx] > 0:
            recs.append((str(item_sim.index[idx]), float(scores[idx])))

    if len(recs) < top_n:
        seen = {c for c, _ in recs} | set(user_item.columns[bought_mask])
        for code in popular_items:
            if code not in seen:
                recs.append((code, 0.0))
                if len(recs) >= top_n:
                    break
    return recs


def _evaluate_recommender(
    ground_truth: dict[str, set[str]],
    rec_fn: Any,
) -> dict[str, float]:
    """Compute Precision@5, Recall@5, Hit Rate@5, and Hit Rate@10 across holdout users."""
    p5_list: list[float] = []
    r5_list: list[float] = []
    hr5_list: list[float] = []
    hr10_list: list[float] = []

    for cid, truth in ground_truth.items():
        if not truth:
            continue
        recs_10 = rec_fn(cid, 10)
        recs_5 = recs_10[:5]
        hits_5 = len(set(recs_5) & truth)
        hits_10 = len(set(recs_10) & truth)
        p5_list.append(hits_5 / 5.0)
        r5_list.append(hits_5 / len(truth))
        hr5_list.append(1.0 if hits_5 > 0 else 0.0)
        hr10_list.append(1.0 if hits_10 > 0 else 0.0)

    n_eval = len(p5_list)
    if n_eval == 0:
        return {
            "precision_at_5": 0.0,
            "recall_at_5": 0.0,
            "hit_rate_at_5": 0.0,
            "hit_rate_at_10": 0.0,
            "evaluated_users": 0,
        }
    return {
        "precision_at_5": round(float(np.mean(p5_list)), 4),
        "recall_at_5": round(float(np.mean(r5_list)), 4),
        "hit_rate_at_5": round(float(np.mean(hr5_list)), 4),
        "hit_rate_at_10": round(float(np.mean(hr10_list)), 4),
        "evaluated_users": n_eval,
    }


def train(
    *,
    mode: str | None = None,
    country: str | None = None,
    max_items: int = 500,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Evaluate Popularity baseline vs Item-Based CF and save full CF artifact.

    Uses all countries available in the cleaned dataset by default (so ``raw``
    mode evaluates on ~2,800+ repeat customers across the UK & Europe for high
    statistical power, while ``sample`` mode uses the committed Germany subset).
    Restricting the item-similarity catalog to the top ``max_items`` products
    keeps cosine similarity fast and memory-light.
    """
    settings = get_settings()
    resolved_mode = mode or settings.data_mode
    scope_label = country if country is not None else (
        "All Countries" if resolved_mode == "raw" else settings.retail_default_country
    )

    df_retail = filter_product_lines(
        load_clean_retail_data(mode=resolved_mode, country=country)
    )
    if max_items is not None and df_retail["StockCode"].nunique() > max_items:
        top_codes = df_retail["StockCode"].value_counts().head(max_items).index
        df_retail = df_retail[df_retail["StockCode"].isin(top_codes)].copy()

    train_df, ground_truth = _split_leave_last_invoice(df_retail)

    train_matrix = build_customer_item_matrix(train_df)
    train_popular = (
        train_df.groupby("StockCode")["InvoiceNo"]
        .nunique()
        .sort_values(ascending=False)
        .index.astype(str)
        .tolist()
    )

    # Baseline: Popularity recommender
    t0 = time.perf_counter()
    pop_metrics = _evaluate_recommender(
        ground_truth,
        lambda cid, k: _recommend_popularity(cid, train_matrix, train_popular, k),
    )
    pop_elapsed = time.perf_counter() - t0
    noise_note = (
        "; small sample—metrics subject to statistical noise"
        if pop_metrics["evaluated_users"] < 200
        else ""
    )
    log_experiment(
        data_mode=resolved_mode,
        task="recommendation",
        model_name="PopularityBaseline",
        role="baseline",
        primary_metric_name="hit_rate_at_5",
        primary_metric_value=pop_metrics["hit_rate_at_5"],
        metrics=pop_metrics,
        train_time_sec=pop_elapsed,
        notes=(
            f"Top-N popular unseen items ({scope_label}, "
            f"top {min(max_items, df_retail['StockCode'].nunique())} items){noise_note}"
        ),
        experiments_dir=experiments_dir,
    )

    # Improved: Item-Based Collaborative Filtering (Cosine Similarity)
    t0 = time.perf_counter()
    train_sim = _fit_item_similarity(train_matrix)
    cf_metrics = _evaluate_recommender(
        ground_truth,
        lambda cid, k: [
            code for code, _ in _recommend_item_cf(cid, train_matrix, train_sim, train_popular, k)
        ],
    )
    cf_elapsed = time.perf_counter() - t0
    log_experiment(
        data_mode=resolved_mode,
        task="recommendation",
        model_name="ItemBasedCF_Cosine",
        role="improved",
        primary_metric_name="hit_rate_at_5",
        primary_metric_value=cf_metrics["hit_rate_at_5"],
        metrics=cf_metrics,
        train_time_sec=cf_elapsed,
        notes=(
            f"Item-item cosine similarity on log1p quantities ({scope_label}, "
            f"{cf_metrics['evaluated_users']} holdout users){noise_note}"
        ),
        experiments_dir=experiments_dir,
    )

    # Fit final production artifact on all cleaned transactions for serving
    full_matrix = build_customer_item_matrix(df_retail)
    full_sim = _fit_item_similarity(full_matrix)
    full_popular = (
        df_retail.groupby("StockCode")["InvoiceNo"]
        .nunique()
        .sort_values(ascending=False)
        .index.astype(str)
        .tolist()
    )
    item_descriptions = (
        df_retail.groupby("StockCode")["Description"]
        .agg(lambda s: str(s.mode().iloc[0]) if not s.mode().empty else str(s.iloc[0]))
        .to_dict()
    )

    artifact = {
        "model_name": "ItemBasedCF_Cosine",
        "country": scope_label,
        "user_item_matrix": full_matrix,
        "item_similarity": full_sim,
        "popular_items": full_popular,
        "item_descriptions": item_descriptions,
    }
    version, version_dir = save_versioned_artifact(
        task="recommendation",
        artifact=artifact,
        metrics=cf_metrics,
        metadata={
            "data_mode": resolved_mode,
            "scope": scope_label,
            "n_customers": int(full_matrix.shape[0]),
            "n_items": int(full_matrix.shape[1]),
        },
        models_dir=models_dir,
    )

    return {
        "task": "recommendation",
        "version": version,
        "version_dir": str(version_dir),
        "metrics": cf_metrics,
        "baseline_metrics": pop_metrics,
    }


def predict(
    customer_id: str,
    *,
    top_n: int = 5,
    artifact: dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Return top-N recommended products for ``customer_id`` (with cold-start fallback)."""
    if artifact is None:
        artifact, info = load_latest_artifact("recommendation", models_dir=models_dir)
        version = info["version"]
    else:
        version = artifact.get("version", "in_memory")

    cid = str(customer_id).strip()
    user_item: pd.DataFrame = artifact["user_item_matrix"]
    item_sim: pd.DataFrame = artifact["item_similarity"]
    popular: list[str] = artifact["popular_items"]
    descriptions: dict[str, str] = artifact["item_descriptions"]

    is_known = cid in user_item.index
    recs = _recommend_item_cf(cid, user_item, item_sim, popular, top_n)

    return {
        "customer_id": cid,
        "strategy": "item_based_cf" if is_known else "popularity_cold_start",
        "model_name": artifact["model_name"],
        "model_version": version,
        "recommendations": [
            {
                "stock_code": code,
                "description": descriptions.get(code, "Unknown Product"),
                "score": round(float(score), 4),
            }
            for code, score in recs
        ],
    }


def similar_items(
    stock_code: str,
    *,
    top_n: int = 5,
    artifact: dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Return top-N most similar items for a given ``stock_code``."""
    if artifact is None:
        artifact, info = load_latest_artifact("recommendation", models_dir=models_dir)
        version = info["version"]
    else:
        version = artifact.get("version", "in_memory")

    code = str(stock_code).strip()
    item_sim: pd.DataFrame = artifact["item_similarity"]
    descriptions: dict[str, str] = artifact["item_descriptions"]

    if code not in item_sim.index:
        raise KeyError(f"StockCode '{code}' not found in recommendation catalog.")

    sims = item_sim.loc[code].sort_values(ascending=False).head(top_n)
    return {
        "stock_code": code,
        "description": descriptions.get(code, "Unknown Product"),
        "model_name": artifact["model_name"],
        "model_version": version,
        "similar_items": [
            {
                "stock_code": str(item_code),
                "description": descriptions.get(str(item_code), "Unknown Product"),
                "similarity": round(float(score), 4),
            }
            for item_code, score in sims.items()
        ],
    }

