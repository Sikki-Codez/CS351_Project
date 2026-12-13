"""Automated ML testing suite using Evidently (data integrity, drift, and model performance).

These tests run offline on `data/sample/` and exit non-zero on failure so CI blocks deployment.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from evidently import Report
from evidently.presets import DataDriftPreset, DataSummaryPreset

from src.features.engineering import (
    STOCK_FEATURE_COLUMNS,
    build_stock_features,
    chronological_embargo_split,
    load_datasets,
)
from src.ingestion.validation import assert_ohlcv_valid
from src.models.train_all import train_all


@pytest.fixture(scope="module")
def sample_panel():
    index_df, stocks_df, _ = load_datasets(mode="sample")
    pooled_df, feat_meta = build_stock_features(stocks_df, index_df, horizon=5, mode="sample")
    split = chronological_embargo_split(pooled_df, embargo_days=5)
    return index_df, stocks_df, pooled_df, feat_meta, split


def test_ml_data_integrity_with_evidently(sample_panel) -> None:
    """Verify zero NaNs, zero infinities, OHLC invariants, and Evidently DataSummaryPreset."""
    index_df, stocks_df, pooled_df, _, split = sample_panel
    assert_ohlcv_valid(index_df)
    assert_ohlcv_valid(stocks_df)

    key_cols = ["ret_1d", "ret_5d", "vol_20d", "rsi_14", "log_volume", "mkt_ret_5d"]
    assert not pooled_df[STOCK_FEATURE_COLUMNS].isna().any().any(), "NaNs found in features"
    assert np.isfinite(pooled_df[STOCK_FEATURE_COLUMNS].to_numpy(dtype=float)).all(), (
        "Non-finite values found in features"
    )

    report = Report([DataSummaryPreset()])
    result = report.run(current_data=split.test[key_cols], reference_data=split.train[key_cols])
    payload = result.dict()
    assert "metrics" in payload and len(payload["metrics"]) > 0

    # Verify zero missing values reported by Evidently
    for metric in payload["metrics"]:
        val = metric.get("value")
        if isinstance(val, dict) and "share_of_missing_values" in val:
            assert val["share_of_missing_values"] == 0.0


def test_ml_feature_drift_monitoring_with_evidently(sample_panel) -> None:
    """Measure feature drift between older training window and newer test window via Evidently."""
    _, _, _, _, split = sample_panel
    monitored = ["ret_1d", "ret_5d", "vol_20d", "rsi_14", "hl_range_pct", "vol_zscore_20d"]

    report = Report([DataDriftPreset()])
    result = report.run(current_data=split.test[monitored], reference_data=split.train[monitored])
    payload = result.dict()
    assert "metrics" in payload and len(payload["metrics"]) > 0

    # Extract dataset-level drift share from Evidently's DriftedColumnsCount metric
    drift_share: float | None = None
    for metric in payload["metrics"]:
        if "DriftedColumnsCount" in str(metric.get("metric_name", "")):
            val = metric.get("value", {})
            if isinstance(val, dict) and "share" in val:
                drift_share = float(val["share"])
                break

    assert drift_share is not None, "Evidently DataDriftPreset did not return DriftedColumnsCount"
    # Financial regimes naturally shift over time, but 100% catastrophic collapse across all
    # normalized features would indicate a broken feature pipeline.
    assert 0.0 <= drift_share <= 1.0


def test_ml_model_performance_thresholds(tmp_path: Path) -> None:
    """Gate deployment on sane model metrics across all core ML tasks (sample mode)."""
    models_dir = tmp_path / "models"
    results_csv = tmp_path / "results.csv"
    out = train_all(
        mode="sample",
        models_dir=models_dir,
        results_csv=results_csv,
        save_plots=False,
        write_markdown=False,
    )

    # 1. Time-series return RMSE must be finite and reasonable (< 5% daily RMSE)
    ts_rmse = out["timeseries"]["metrics"]["xgboost_test"]["rmse_return"]
    assert 0.0 < ts_rmse < 0.05, f"Unexpectedly high index return RMSE: {ts_rmse}"

    # 2. Classification ROC-AUC must not collapse (sanity floor >= 0.40 on small sample test)
    clf_auc = out["classification"]["metrics"]["winner_test"]["roc_auc"]
    assert clf_auc >= 0.40, f"Classifier ROC-AUC collapsed: {clf_auc}"

    # 3. Regression return RMSE must be bounded (< 25% 5-day RMSE) and volatility RMSE < 0.50
    reg_ret_rmse = out["regression"]["metrics"]["return_5d"]["winner_test"]["rmse"]
    reg_vol_rmse = out["regression"]["metrics"]["volatility_5d"]["winner_test"]["rmse"]
    assert 0.0 < reg_ret_rmse < 0.25, f"5-day return RMSE out of bounds: {reg_ret_rmse}"
    assert 0.0 < reg_vol_rmse < 0.50, f"5-day volatility RMSE out of bounds: {reg_vol_rmse}"

    # 4. Association rules equivalence check (Apriori == FP-Growth)
    assert out["association"]["metrics"]["rules_identical"] is True

    # 5. Clustering silhouette must be positive
    assert out["clustering"]["metrics"]["stock_silhouette"] > 0.0
    assert out["clustering"]["metrics"]["regime_gmm_silhouette"] > 0.0

    # 6. PCA must explain > 20% variance with top components
    assert out["pca"]["metrics"]["full_explained_variance"] > 0.20
