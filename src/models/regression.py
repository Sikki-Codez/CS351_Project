"""Task 3: Pooled Next-5-Day Return & Volatility Regression (Decision Tree vs Random Forest)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.tree import DecisionTreeRegressor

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

    dt = DecisionTreeRegressor(max_depth=5, min_samples_leaf=25, random_state=42)
    dt.fit(X_tr, y_tr)
    d_tr = _reg_metrics(y_tr, dt.predict(X_tr))
    d_va = _reg_metrics(y_va, dt.predict(X_va))
    d_te = _reg_metrics(y_te, dt.predict(X_te))

    rf = RandomForestRegressor(
        n_estimators=120 if mode == "full" else 70,
        max_depth=7,
        min_samples_leaf=20,
        max_features="sqrt",
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_tr, y_tr)
    rf_tr = _reg_metrics(y_tr, rf.predict(X_tr))
    rf_va = _reg_metrics(y_va, rf.predict(X_va))
    rf_te = _reg_metrics(y_te, rf.predict(X_te))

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
        ("DecisionTreeRegressor", dt, d_tr, d_va, d_te),
        ("RandomForestRegressor", rf, rf_tr, rf_va, rf_te),
    ]
    winner_name, winner_model, w_tr, w_va, w_te = min(candidates, key=lambda c: c[3]["rmse"])

    for name, _, tr_m, va_m, te_m in candidates:
        log_experiment(
            task=task_label,
            model_name=name,
            variant="baseline" if name == "DecisionTreeRegressor" else "improved",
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
        "decision_tree_test": d_te,
        "rf_test": rf_te,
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
                summ["naive_mean_test"]["rmse"],
                summ["decision_tree_test"]["rmse"],
                summ["rf_test"]["rmse"],
            ]
            ax.bar(
                ["NaiveMean", "DecisionTree", "RandomForest"],
                vals,
                color=["#aeb6bf", "#85c1e9", "#58d68d"],
            )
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
