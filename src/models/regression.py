"""Task 3: Pooled Next-5-Day Return & Volatility Regression (Ridge vs XGBoost/HGB)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.engineering import STOCK_FEATURE_COLUMNS, chronological_embargo_split
from src.models.registry import save_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _reg_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 6),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 6),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
    }


def _train_single_target(
    X_tr: pd.DataFrame,
    y_tr: np.ndarray,
    X_va: pd.DataFrame,
    y_va: np.ndarray,
    X_te: pd.DataFrame,
    y_te: np.ndarray,
    task_label: str,
    mode: str,
    results_csv: Path | None,
) -> tuple[str, Any, dict[str, Any]]:
    naive = DummyRegressor(strategy="mean")
    naive.fit(X_tr, y_tr)
    n_tr = _reg_metrics(y_tr, naive.predict(X_tr))
    n_va = _reg_metrics(y_va, naive.predict(X_va))
    n_te = _reg_metrics(y_te, naive.predict(X_te))

    ridge = Pipeline([("scaler", StandardScaler()), ("reg", Ridge(alpha=10.0))])
    ridge.fit(X_tr, y_tr)
    r_tr = _reg_metrics(y_tr, ridge.predict(X_tr))
    r_va = _reg_metrics(y_va, ridge.predict(X_va))
    r_te = _reg_metrics(y_te, ridge.predict(X_te))

    hgb = HistGradientBoostingRegressor(
        max_depth=4,
        learning_rate=0.03,
        max_iter=150 if mode == "full" else 80,
        l2_regularization=5.0,
        random_state=42,
    )
    hgb.fit(X_tr, y_tr)
    h_tr = _reg_metrics(y_tr, hgb.predict(X_tr))
    h_va = _reg_metrics(y_va, hgb.predict(X_va))
    h_te = _reg_metrics(y_te, hgb.predict(X_te))

    xgb = XGBRegressor(
        max_depth=3,
        learning_rate=0.03,
        n_estimators=150 if mode == "full" else 80,
        subsample=0.8,
        colsample_bytree=0.8,
        reg_lambda=5.0,
        random_state=42,
        n_jobs=2,
    )
    xgb.fit(X_tr, y_tr)
    x_tr = _reg_metrics(y_tr, xgb.predict(X_tr))
    x_va = _reg_metrics(y_va, xgb.predict(X_va))
    x_te = _reg_metrics(y_te, xgb.predict(X_te))

    log_experiment(
        task=task_label,
        model_name="NaiveMeanBaseline",
        variant="baseline",
        mode=mode,
        primary_metric="rmse",
        primary_value=n_te["rmse"],
        val_primary_value=n_va["rmse"],
        train_primary_value=n_tr["rmse"],
        details={"train": n_tr, "val": n_va, "test": n_te},
        results_csv=results_csv,
    )

    candidates = [
        ("Ridge", ridge, r_tr, r_va, r_te),
        ("HistGradientBoosting", hgb, h_tr, h_va, h_te),
        ("XGBoostRegressor", xgb, x_tr, x_va, x_te),
    ]
    winner_name, winner_model, w_tr, w_va, w_te = min(candidates, key=lambda c: c[3]["rmse"])

    for name, _, tr_m, va_m, te_m in candidates:
        log_experiment(
            task=task_label,
            model_name=name,
            variant="baseline" if name == "Ridge" else "improved",
            mode=mode,
            primary_metric="rmse",
            primary_value=te_m["rmse"],
            val_primary_value=va_m["rmse"],
            train_primary_value=tr_m["rmse"],
            details={"train": tr_m, "val": va_m, "test": te_m},
            results_csv=results_csv,
        )

    summary = {
        "selected_model": winner_name,
        "naive_mean_test": n_te,
        "ridge_test": r_te,
        "hgb_test": h_te,
        "xgboost_test": x_te,
        "winner_train": w_tr,
        "winner_val": w_va,
        "winner_test": w_te,
    }
    return winner_name, winner_model, summary


def train(
    pooled_df: pd.DataFrame,
    feature_meta: dict[str, Any],
    mode: str = "full",
    models_dir: Path | None = None,
    results_csv: Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Train pooled regression models for next-5-day return and next-5-day volatility."""
    split = chronological_embargo_split(pooled_df, embargo_days=5)
    X_tr = split.train[STOCK_FEATURE_COLUMNS]
    X_va = split.val[STOCK_FEATURE_COLUMNS]
    X_te = split.test[STOCK_FEATURE_COLUMNS]

    ret_name, ret_model, ret_summary = _train_single_target(
        X_tr,
        split.train["target_ret_5d"].to_numpy(),
        X_va,
        split.val["target_ret_5d"].to_numpy(),
        X_te,
        split.test["target_ret_5d"].to_numpy(),
        task_label="regression_return_5d",
        mode=mode,
        results_csv=results_csv,
    )

    vol_name, vol_model, vol_summary = _train_single_target(
        X_tr,
        split.train["target_vol_5d"].to_numpy(),
        X_va,
        split.val["target_vol_5d"].to_numpy(),
        X_te,
        split.test["target_vol_5d"].to_numpy(),
        task_label="regression_volatility_5d",
        mode=mode,
        results_csv=results_csv,
    )

    if save_plots:
        fig_dir = get_settings().docs_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.4))
        for ax, title, summ in [
            (axes[0], "Next-5-Day Return Test RMSE (Lower = Better)", ret_summary),
            (axes[1], "Next-5-Day Volatility Test RMSE (Lower = Better)", vol_summary),
        ]:
            vals = [
                summ["ridge_test"]["rmse"],
                summ["hgb_test"]["rmse"],
                summ["xgboost_test"]["rmse"],
            ]
            ax.bar(["Ridge", "HistGB", "XGBoost"], vals, color=["#85c1e9", "#58d68d", "#2e86c1"])
            ax.set_title(title)
            ax.set_ylabel("RMSE")
        plt.tight_layout()
        fig.savefig(fig_dir / "regression_comparison.png", dpi=150)
        plt.close(fig)

    artifact = {
        "return_model": ret_model,
        "return_model_name": ret_name,
        "volatility_model": vol_model,
        "volatility_model_name": vol_name,
        "feature_columns": STOCK_FEATURE_COLUMNS,
        "sector_to_code": feature_meta.get("sector_to_code", {}),
    }
    metrics = {"return_5d": ret_summary, "volatility_5d": vol_summary}
    metadata = {
        "mode": mode,
        "return_model_name": ret_name,
        "volatility_model_name": vol_name,
        "embargo_days": split.embargo_days,
        "train_dates": split.train_dates,
        "val_dates": split.val_dates,
        "test_dates": split.test_dates,
        "feature_columns": STOCK_FEATURE_COLUMNS,
    }
    version_dir = save_model_artifact(
        "regression", artifact, metrics, metadata, models_dir=models_dir
    )
    return {"version_dir": str(version_dir), "metrics": metrics}


def predict(artifact: dict[str, Any], features_df: pd.DataFrame) -> pd.DataFrame:
    """Predict next-5-day return and annualized realized volatility."""
    cols = artifact["feature_columns"]
    X = features_df[cols].astype(float)
    pred_ret = artifact["return_model"].predict(X)
    pred_vol = np.clip(artifact["volatility_model"].predict(X), 0.0, None)
    return pd.DataFrame(
        {
            "predicted_return_5d": np.round(pred_ret, 6),
            "predicted_volatility_5d": np.round(pred_vol, 6),
        }
    )
