"""Offline unit tests for Stage 2 causal features, embargo splits, ML tasks, and backtest."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.features.engineering import (
    STOCK_FEATURE_COLUMNS,
    build_stock_features,
    chronological_embargo_split,
    load_datasets,
)
from src.models import (
    association,
    classification,
    clustering,
    pca_reduction,
    recommendation,
    regression,
    timeseries,
)
from src.models.registry import load_latest_model
from src.models.train_all import train_all


def test_embargo_split_has_strict_chronological_gap() -> None:
    index_df, stocks_df, _ = load_datasets(mode="sample")
    pooled_df, meta = build_stock_features(stocks_df, index_df, horizon=5, mode="sample")
    assert meta["final_symbols"] >= 8
    assert not pooled_df[STOCK_FEATURE_COLUMNS].isna().any().any()

    split = chronological_embargo_split(pooled_df, embargo_days=5)
    all_dates = pd.Index(np.sort(pooled_df["date"].unique()))
    train_end_pos = int(all_dates.get_loc(split.train["date"].max()))
    val_start_pos = int(all_dates.get_loc(split.val["date"].min()))
    val_end_pos = int(all_dates.get_loc(split.val["date"].max()))
    test_start_pos = int(all_dates.get_loc(split.test["date"].min()))

    assert val_start_pos - train_end_pos > 5
    assert test_start_pos - val_end_pos > 5


def test_train_all_sample_mode_and_predict_end_to_end(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    results_csv = tmp_path / "results.csv"

    out = train_all(
        mode="sample",
        models_dir=models_dir,
        results_csv=results_csv,
        save_plots=False,
        write_markdown=False,
    )
    assert results_csv.exists()
    assert out["association"]["metrics"]["rules_identical"] is True
    assert out["backtest"]["rebalance_weeks"] > 0

    # Verify every task saved a loadable latest.json and predict() works
    index_df, stocks_df, _ = load_datasets(mode="sample")
    pooled_df, _ = build_stock_features(stocks_df, index_df, horizon=5, mode="sample")
    sample_row = pooled_df.tail(2)

    ts_art, _, _ = load_latest_model("timeseries", models_dir=models_dir)
    fc = timeseries.predict(ts_art, index_df, horizon=3)
    assert len(fc) == 3

    clf_art, _, _ = load_latest_model("classification", models_dir=models_dir)
    clf_pred = classification.predict(clf_art, sample_row)
    assert set(clf_pred["predicted_direction"]).issubset({"UP", "DOWN"})
    assert ((clf_pred["prob_up_5d"] >= 0) & (clf_pred["prob_up_5d"] <= 1)).all()

    reg_art, _, _ = load_latest_model("regression", models_dir=models_dir)
    reg_pred = regression.predict(reg_art, sample_row)
    assert (reg_pred["predicted_volatility_5d"] >= 0).all()

    clu_art, _, _ = load_latest_model("clustering", models_dir=models_dir)
    seg = clustering.predict(clu_art, "OGDC")
    assert seg["symbol"] == "OGDC"

    pca_art, _, _ = load_latest_model("pca", models_dir=models_dir)
    dummy_rets = pd.DataFrame([{s: 0.01 for s in pca_art["symbols"]}])
    proj = pca_reduction.predict(pca_art, dummy_rets)
    assert proj.shape[0] == 1

    assoc_art, _, _ = load_latest_model("association", models_dir=models_dir)
    rules = association.predict(assoc_art, limit=5)
    assert isinstance(rules, list)

    rec_art, _, _ = load_latest_model("recommendation", models_dir=models_dir)
    sim = recommendation.predict(rec_art, "OGDC", top_n=3)
    assert len(sim) == 3
    recs = recommendation.recommend_for_profile(
        rec_art, risk_profile="moderate", holdings=["OGDC"], top_n=3
    )
    assert len(recs) == 3
    assert all(r["symbol"] != "OGDC" for r in recs)
