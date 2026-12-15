"""Task 1: Time Series Forecasting (KSE-100 index & pooled stock returns)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.engineering import (
    INDEX_FEATURE_COLUMNS,
    build_index_features,
    chronological_embargo_split,
)
from src.models.registry import save_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _ts_metrics(
    y_true_ret: np.ndarray,
    y_pred_ret: np.ndarray,
    base_close: np.ndarray,
) -> dict[str, float]:
    rmse = float(root_mean_squared_error(y_true_ret, y_pred_ret))
    mae = float(mean_absolute_error(y_true_ret, y_pred_ret))
    true_close = base_close * (1.0 + y_true_ret)
    pred_close = base_close * (1.0 + y_pred_ret)
    mape = float(np.mean(np.abs((true_close - pred_close) / np.clip(true_close, 1e-6, None))) * 100)
    dir_acc = float(np.mean((y_pred_ret > 0) == (y_true_ret > 0)))
    return {
        "rmse_return": round(rmse, 6),
        "mae_return": round(mae, 6),
        "mape_level_pct": round(mape, 4),
        "directional_accuracy": round(dir_acc, 4),
    }


def train(
    index_df: pd.DataFrame,
    mode: str = "full",
    models_dir: Path | None = None,
    results_csv: Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Train Naive persistence baseline vs CPU Artificial Neural Network (MLP) on KSE-100 index."""
    feat_df = build_index_features(index_df, horizon=1)
    split = chronological_embargo_split(feat_df, embargo_days=5)

    X_train, y_train = split.train[INDEX_FEATURE_COLUMNS], split.train["target_ret"].to_numpy()
    X_val, y_val = split.val[INDEX_FEATURE_COLUMNS], split.val["target_ret"].to_numpy()
    X_test, y_test = split.test[INDEX_FEATURE_COLUMNS], split.test["target_ret"].to_numpy()
    c_train = split.train["close"].to_numpy()
    c_val = split.val["close"].to_numpy()
    c_test = split.test["close"].to_numpy()

    # 1. Baseline: Naive persistence (predicted return = 0, tomorrow's close = today's close)
    naive_val_m = _ts_metrics(y_val, np.zeros_like(y_val), c_val)
    naive_test_m = _ts_metrics(y_test, np.zeros_like(y_test), c_test)

    # 2. Improved: CPU-only Artificial Neural Network (MLPRegressor) tuned on validation split
    best_model: Pipeline | None = None
    best_val_rmse = float("inf")
    best_params: dict[str, Any] = {}
    grid = [
        {"hidden_layer_sizes": (32, 16), "alpha": 0.1},
        {"hidden_layer_sizes": (64, 32), "alpha": 0.05},
    ]
    for params in grid:
        mdl = Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "ann",
                    MLPRegressor(
                        **params,
                        activation="relu",
                        max_iter=300,
                        early_stopping=True,
                        validation_fraction=0.15,
                        n_iter_no_change=15,
                        random_state=42,
                    ),
                ),
            ]
        )
        mdl.fit(X_train, y_train)
        val_pred = mdl.predict(X_val)
        val_rmse = float(root_mean_squared_error(y_val, val_pred))
        if val_rmse < best_val_rmse:
            best_val_rmse = val_rmse
            best_model = mdl
            best_params = params

    assert best_model is not None
    ann_train_m = _ts_metrics(y_train, best_model.predict(X_train), c_train)
    ann_val_m = _ts_metrics(y_val, best_model.predict(X_val), c_val)
    ann_test_pred = best_model.predict(X_test)
    ann_test_m = _ts_metrics(y_test, ann_test_pred, c_test)

    # Log baseline and improved variants
    log_experiment(
        task="timeseries_kse100",
        model_name="NaivePersistence",
        variant="baseline",
        mode=mode,
        primary_metric="rmse_return",
        primary_value=naive_test_m["rmse_return"],
        val_primary_value=naive_val_m["rmse_return"],
        details={"test": naive_test_m, "val": naive_val_m},
        results_csv=results_csv,
    )
    log_experiment(
        task="timeseries_kse100",
        model_name="ANN_MLPRegressor",
        variant="improved",
        mode=mode,
        primary_metric="rmse_return",
        primary_value=ann_test_m["rmse_return"],
        val_primary_value=ann_val_m["rmse_return"],
        train_primary_value=ann_train_m["rmse_return"],
        details={"params": best_params, "test": ann_test_m, "val": ann_val_m, "train": ann_train_m},
        results_csv=results_csv,
    )

    if save_plots:
        fig_dir = get_settings().docs_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        dates = split.test["date"]
        actual_lvl = c_test * (1.0 + y_test)
        ann_lvl = c_test * (1.0 + ann_test_pred)
        fig, ax = plt.subplots(figsize=(11, 4.8))
        ax.plot(dates, actual_lvl, label="Actual Next-Day Close", color="#1b2631", linewidth=1.6)
        ax.plot(
            dates, c_test, label="Naive Persistence", color="#e67e22", alpha=0.8, linestyle="--"
        )
        ax.plot(dates, ann_lvl, label="ANN (MLP Neural Net)", color="#2980b9", alpha=0.85)
        ax.set_title(f"KSE-100 Test-Period 1-Day Ahead Forecast ({mode} mode)")
        ax.set_ylabel("Index Level (Points)")
        ax.set_xlabel("Date")
        ax.legend()
        plt.tight_layout()
        fig.savefig(fig_dir / "ts_kse100_forecast.png", dpi=150)
        plt.close(fig)

    artifact = {
        "model": best_model,
        "feature_columns": INDEX_FEATURE_COLUMNS,
        "recent_close_mean_ret": float(np.mean(y_train)),
    }
    metrics = {
        "naive_test": naive_test_m,
        "ann_train": ann_train_m,
        "ann_val": ann_val_m,
        "ann_test": ann_test_m,
    }
    metadata = {
        "mode": mode,
        "model_name": "ANN_MLPRegressor",
        "best_params": best_params,
        "embargo_days": split.embargo_days,
        "train_dates": split.train_dates,
        "val_dates": split.val_dates,
        "test_dates": split.test_dates,
        "feature_columns": INDEX_FEATURE_COLUMNS,
    }
    version_dir = save_model_artifact(
        "timeseries", artifact, metrics, metadata, models_dir=models_dir
    )
    return {"version_dir": str(version_dir), "metrics": metrics}


def predict(
    artifact: dict[str, Any],
    history_df: pd.DataFrame,
    horizon: int = 5,
) -> list[dict[str, Any]]:
    """Produce recursive multi-step close & return forecasts from recent OHLCV history."""
    model = artifact["model"]
    feat_cols = artifact["feature_columns"]
    work = history_df.sort_values("date").tail(80).copy().reset_index(drop=True)
    forecasts: list[dict[str, Any]] = []

    for step in range(1, horizon + 1):
        close = work["close"].astype(float)
        ret_1d = close.pct_change(1)
        last_close = float(close.iloc[-1])
        sma5 = float(close.tail(5).mean())
        sma20 = float(close.tail(20).mean())
        sma50 = float(close.tail(50).mean())
        delta = close.diff()
        gain = float(delta.clip(lower=0.0).tail(14).mean())
        loss = float((-delta.clip(upper=0.0)).tail(14).mean())
        rsi_14 = 100.0 - (100.0 / (1.0 + gain / loss)) if loss > 0 else 50.0
        next_date = pd.to_datetime(work["date"].iloc[-1]) + pd.offsets.BDay(1)

        row = {
            "ret_1d": float(ret_1d.iloc[-1]) if pd.notna(ret_1d.iloc[-1]) else 0.0,
            "ret_2d": float(close.pct_change(2).iloc[-1]) if len(close) > 2 else 0.0,
            "ret_3d": float(close.pct_change(3).iloc[-1]) if len(close) > 3 else 0.0,
            "ret_5d": float(close.pct_change(5).iloc[-1]) if len(close) > 5 else 0.0,
            "ret_10d": float(close.pct_change(10).iloc[-1]) if len(close) > 10 else 0.0,
            "ret_20d": float(close.pct_change(20).iloc[-1]) if len(close) > 20 else 0.0,
            "vol_5d": float(ret_1d.tail(5).std() * np.sqrt(252.0)),
            "vol_20d": float(ret_1d.tail(20).std() * np.sqrt(252.0)),
            "close_to_sma5": last_close / sma5 - 1.0,
            "close_to_sma20": last_close / sma20 - 1.0,
            "close_to_sma50": last_close / sma50 - 1.0,
            "rsi_14": rsi_14,
            "hl_range_pct": float((work["high"].iloc[-1] - work["low"].iloc[-1]) / last_close),
            "day_of_week": float(next_date.dayofweek),
        }
        X_step = pd.DataFrame([row])[feat_cols].fillna(0.0)
        pred_ret = float(np.clip(model.predict(X_step)[0], -0.10, 0.10))
        pred_close = last_close * (1.0 + pred_ret)
        forecasts.append(
            {
                "step": step,
                "date": next_date.strftime("%Y-%m-%d"),
                "predicted_return": round(pred_ret, 6),
                "predicted_close": round(pred_close, 2),
            }
        )
        new_row = pd.DataFrame(
            [
                {
                    "date": next_date,
                    "open": pred_close,
                    "high": pred_close,
                    "low": pred_close,
                    "close": pred_close,
                    "volume": float(work["volume"].tail(5).mean()),
                }
            ]
        )
        work = pd.concat([work, new_row], ignore_index=True)

    return forecasts
