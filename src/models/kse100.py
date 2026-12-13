"""KSE-100 chronological time series forecasting (Naive + ARIMA vs XGBoost lag/rolling)."""

from __future__ import annotations

import time
import warnings
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import TimeSeriesSplit
from statsmodels.tsa.arima.model import ARIMA
from xgboost import XGBRegressor

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.kse100_features import (
    KSE_LAG_FEATURE_COLS,
    build_kse100_supervised_features,
)
from src.ingestion.kse100 import load_clean_kse100_data
from src.models.registry import load_latest_artifact, save_versioned_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _ts_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    prev_close: np.ndarray,
) -> dict[str, float]:
    """Compute RMSE, MAE, MAPE (%), and next-day directional accuracy."""
    rmse = float(root_mean_squared_error(y_true, y_pred))
    mae = float(mean_absolute_error(y_true, y_pred))
    mape = float(np.mean(np.abs((y_true - y_pred) / np.clip(np.abs(y_true), 1e-6, None))) * 100.0)
    actual_dir = np.sign(y_true - prev_close)
    pred_dir = np.sign(y_pred - prev_close)
    dir_acc = float(np.mean(actual_dir == pred_dir))
    return {
        "rmse": round(rmse, 2),
        "mae": round(mae, 2),
        "mape": round(mape, 4),
        "directional_accuracy": round(dir_acc, 4),
    }


def _arima_one_step_forecast(train_close: np.ndarray, test_close: np.ndarray) -> np.ndarray:
    """Fit ARIMA(1,1,1) on training data and generate leak-free 1-step test forecasts."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        model = ARIMA(train_close, order=(1, 1, 1))
        fitted = model.fit()

        # Apply fitted ARIMA parameters cleanly across full series without re-fitting
        full_series = np.concatenate([train_close, test_close])
        applied = fitted.apply(full_series)
        preds = applied.predict(start=len(train_close), end=len(full_series) - 1)
    return np.asarray(preds, dtype=float)


def _plot_kse_forecast(
    dates: pd.Series,
    actual: np.ndarray,
    naive_pred: np.ndarray,
    arima_pred: np.ndarray,
    xgb_pred: np.ndarray,
    output_path: Path,
) -> None:
    """Save chronological test-set forecast comparison plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(dates, actual, label="Actual Close", color="black", linewidth=1.8)
    ax.plot(dates, naive_pred, label="Naive (t-1)", linestyle="--", alpha=0.7)
    ax.plot(dates, arima_pred, label="ARIMA(1,1,1)", linestyle=":", alpha=0.8)
    ax.plot(dates, xgb_pred, label="XGBoost (Lag/Rolling)", color="#2ca02c", linewidth=1.4)

    ax.set_title("KSE-100 Chronological Test Split — 1-Step Forecast Comparison")
    ax.set_xlabel("Date")
    ax.set_ylabel("KSE-100 Index Points")
    ax.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def _tune_xgb_on_train_cv(
    x_train: np.ndarray,
    y_train_ret: np.ndarray,
    train_close: np.ndarray,
    train_next_close: np.ndarray,
    *,
    seed: int,
) -> tuple[dict[str, Any], float]:
    """Select XGBoost hyperparameters strictly via TimeSeriesSplit on train data."""
    param_grid = [
        {"n_estimators": 80, "max_depth": 2, "learning_rate": 0.01, "reg_lambda": 25.0},
        {"n_estimators": 120, "max_depth": 2, "learning_rate": 0.02, "reg_lambda": 15.0},
        {"n_estimators": 150, "max_depth": 3, "learning_rate": 0.02, "reg_lambda": 25.0},
        {"n_estimators": 100, "max_depth": 2, "learning_rate": 0.01, "reg_lambda": 50.0},
    ]
    n_splits = 3 if len(x_train) >= 120 else 2
    tscv = TimeSeriesSplit(n_splits=n_splits)

    best_params = param_grid[0]
    best_cv_rmse = float("inf")

    for params in param_grid:
        fold_rmses: list[float] = []
        for tr_idx, val_idx in tscv.split(x_train):
            model = XGBRegressor(
                subsample=0.75,
                colsample_bytree=0.75,
                random_state=seed,
                n_jobs=2,
                **params,
            )
            model.fit(x_train[tr_idx], y_train_ret[tr_idx])
            val_ret = np.clip(model.predict(x_train[val_idx]), -0.05, 0.05)
            val_pred_close = train_close[val_idx] * (1.0 + val_ret)
            fold_rmses.append(float(root_mean_squared_error(train_next_close[val_idx], val_pred_close)))

        mean_rmse = float(np.mean(fold_rmses))
        if mean_rmse < best_cv_rmse:
            best_cv_rmse = mean_rmse
            best_params = params

    return best_params, round(best_cv_rmse, 2)


def train(
    *,
    mode: str | None = None,
    save_plot: bool = True,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Train Naive + ARIMA baselines vs CV-tuned XGBoost lag/rolling model on KSE-100."""
    settings = get_settings()
    resolved_mode = mode or settings.data_mode
    seed = settings.random_seed

    df_clean = load_clean_kse100_data(mode=resolved_mode)
    sup = build_kse100_supervised_features(df_clean)

    # Strictly chronological 80/20 split (test set untouched during tuning)
    split_idx = int(len(sup) * 0.8)
    train_df = sup.iloc[:split_idx].copy()
    test_df = sup.iloc[split_idx:].copy()

    feature_cols = list(KSE_LAG_FEATURE_COLS)
    x_train = train_df[feature_cols].to_numpy(dtype=float)
    y_train_ret = train_df["TargetReturn"].to_numpy(dtype=float)
    train_close = train_df["Close"].to_numpy(dtype=float)
    train_next_close = train_df["TargetClose"].to_numpy(dtype=float)
    x_test = test_df[feature_cols].to_numpy(dtype=float)

    prev_close = test_df["Close"].to_numpy(dtype=float)
    actual_next_close = test_df["TargetClose"].to_numpy(dtype=float)

    # 1. Baseline A: Naive Persistence (y_hat[t+1] = Close[t])
    t0 = time.perf_counter()
    naive_pred = prev_close.copy()
    naive_elapsed = time.perf_counter() - t0
    naive_metrics = _ts_metrics(actual_next_close, naive_pred, prev_close)
    log_experiment(
        data_mode=resolved_mode,
        task="kse100",
        model_name="NaivePersistence",
        role="baseline",
        primary_metric_name="rmse",
        primary_metric_value=naive_metrics["rmse"],
        metrics=naive_metrics,
        train_time_sec=naive_elapsed,
        notes="Random-walk benchmark: next Close = today Close",
        experiments_dir=experiments_dir,
    )

    # 2. Baseline B: ARIMA(1,1,1) on chronological Close series
    t0 = time.perf_counter()
    arima_pred = _arima_one_step_forecast(
        train_close,
        actual_next_close,
    )
    arima_elapsed = time.perf_counter() - t0
    arima_metrics = _ts_metrics(actual_next_close, arima_pred, prev_close)
    log_experiment(
        data_mode=resolved_mode,
        task="kse100",
        model_name="ARIMA(1,1,1)",
        role="baseline",
        primary_metric_name="rmse",
        primary_metric_value=arima_metrics["rmse"],
        metrics=arima_metrics,
        train_time_sec=arima_elapsed,
        notes="Classical univariate ARIMA(1,1,1) fitted strictly on train split",
        experiments_dir=experiments_dir,
    )

    # 3. Improved: XGBoost tuned via TimeSeriesSplit on train ONLY, evaluated once on test
    t0 = time.perf_counter()
    best_params, cv_rmse = _tune_xgb_on_train_cv(
        x_train,
        y_train_ret,
        train_close,
        train_next_close,
        seed=seed,
    )
    xgb = XGBRegressor(
        subsample=0.75,
        colsample_bytree=0.75,
        random_state=seed,
        n_jobs=2,
        **best_params,
    )
    xgb.fit(x_train, y_train_ret)
    pred_ret = np.clip(xgb.predict(x_test), -0.05, 0.05)
    xgb_pred = prev_close * (1.0 + pred_ret)
    xgb_elapsed = time.perf_counter() - t0
    xgb_metrics = _ts_metrics(actual_next_close, xgb_pred, prev_close)
    log_experiment(
        data_mode=resolved_mode,
        task="kse100",
        model_name="XGBoost_LagRolling",
        role="improved",
        primary_metric_name="rmse",
        primary_metric_value=xgb_metrics["rmse"],
        metrics=xgb_metrics,
        train_time_sec=xgb_elapsed,
        notes=(
            f"TimeSeriesSplit CV on train (val_RMSE={cv_rmse}, "
            f"depth={best_params['max_depth']}, reg_lambda={best_params['reg_lambda']}); "
            "evaluated once on held-out test split"
        ),
        experiments_dir=experiments_dir,
    )

    if save_plot:
        _plot_kse_forecast(
            test_df["Date"],
            actual_next_close,
            naive_pred,
            arima_pred,
            xgb_pred,
            settings.figures_dir / "kse100_forecast.png",
        )

    # Fit final serving XGBoost on all supervised rows using the CV-selected hyperparameters
    final_xgb = XGBRegressor(
        subsample=0.75,
        colsample_bytree=0.75,
        random_state=seed,
        n_jobs=2,
        **best_params,
    )
    final_xgb.fit(sup[feature_cols].to_numpy(dtype=float), sup["TargetReturn"].to_numpy(dtype=float))

    recent_history = (
        df_clean[["Date", "Open", "High", "Low", "Close"]].tail(40).reset_index(drop=True)
    )
    artifact = {
        "model_name": "XGBoost_LagRolling",
        "model": final_xgb,
        "feature_columns": feature_cols,
        "recent_history": recent_history,
        "selected_params": best_params,
    }
    version, version_dir = save_versioned_artifact(
        task="kse100",
        artifact=artifact,
        metrics=xgb_metrics,
        metadata={
            "data_mode": resolved_mode,
            "train_rows": int(len(train_df)),
            "test_rows": int(len(test_df)),
            "cv_val_rmse": cv_rmse,
            "selected_params": best_params,
            "last_observed_date": str(df_clean["Date"].max().date()),
            "last_observed_close": round(float(df_clean["Close"].iloc[-1]), 2),
        },
        models_dir=models_dir,
    )

    return {
        "task": "kse100",
        "version": version,
        "version_dir": str(version_dir),
        "metrics": xgb_metrics,
        "naive_metrics": naive_metrics,
        "arima_metrics": arima_metrics,
    }


def _next_business_day(date: pd.Timestamp) -> pd.Timestamp:
    """Advance ``date`` to the next weekday (Mon–Fri)."""
    nxt = date + pd.Timedelta(days=1)
    while nxt.weekday() >= 5:
        nxt += pd.Timedelta(days=1)
    return nxt


def predict(
    horizon: int = 5,
    *,
    artifact: dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> dict[str, Any]:
    """Recursively forecast KSE-100 closing price for the next ``horizon`` trading days."""
    if horizon < 1 or horizon > 60:
        raise ValueError("Forecast horizon must be between 1 and 60 trading days.")

    if artifact is None:
        artifact, info = load_latest_artifact("kse100", models_dir=models_dir)
        version = info["version"]
    else:
        version = artifact.get("version", "in_memory")

    model: XGBRegressor = artifact["model"]
    history = artifact["recent_history"].copy()
    history["Date"] = pd.to_datetime(history["Date"])

    forecasts: list[dict[str, Any]] = []
    for step in range(1, horizon + 1):
        close = history["Close"]
        ret = close.pct_change()
        last_close = float(close.iloc[-1])
        last_date = pd.Timestamp(history["Date"].iloc[-1])
        next_date = _next_business_day(last_date)

        row_features = {
            "ret_lag_1": float(ret.iloc[-1]),
            "ret_lag_2": float(ret.iloc[-2]),
            "ret_lag_3": float(ret.iloc[-3]),
            "ret_lag_5": float(ret.iloc[-5]),
            "ret_lag_10": float(ret.iloc[-10]),
            "ma_ratio_5": float(last_close / close.tail(5).mean() - 1.0),
            "ma_ratio_10": float(last_close / close.tail(10).mean() - 1.0),
            "ma_ratio_20": float(last_close / close.tail(20).mean() - 1.0),
            "rolling_std_5": float(ret.tail(5).std()),
            "rolling_std_10": float(ret.tail(10).std()),
            "rolling_std_20": float(ret.tail(20).std()),
            "hl_range_pct": float(
                (history["High"].iloc[-1] - history["Low"].iloc[-1]) / max(last_close, 1e-6)
            ),
            "oc_return": float(
                (last_close - history["Open"].iloc[-1]) / max(history["Open"].iloc[-1], 1e-6)
            ),
            "day_of_week": float(last_date.dayofweek),
            "month": float(last_date.month),
        }
        x_vec = np.array([[row_features[c] for c in artifact["feature_columns"]]], dtype=float)
        pred_ret = float(np.clip(model.predict(x_vec)[0], -0.05, 0.05))
        pred_close = round(last_close * (1.0 + pred_ret), 2)

        forecasts.append(
            {
                "step": step,
                "date": str(next_date.date()),
                "predicted_close": pred_close,
                "predicted_return_pct": round(pred_ret * 100.0, 4),
            }
        )

        # Append forecasted bar to rolling buffer for recursive multi-step prediction
        new_bar = pd.DataFrame(
            [
                {
                    "Date": next_date,
                    "Open": last_close,
                    "High": max(last_close, pred_close),
                    "Low": min(last_close, pred_close),
                    "Close": pred_close,
                }
            ]
        )
        history = pd.concat([history, new_bar], ignore_index=True)

    return {
        "model_name": artifact["model_name"],
        "model_version": version,
        "last_observed_date": str(pd.Timestamp(artifact["recent_history"]["Date"].iloc[-1]).date()),
        "last_observed_close": round(float(artifact["recent_history"]["Close"].iloc[-1]), 2),
        "horizon": horizon,
        "forecasts": forecasts,
    }
