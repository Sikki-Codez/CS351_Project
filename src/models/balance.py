"""Bank customer account balance regression (Linear Regression vs Gradient Boosting)."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBRegressor

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.bank_features import (
    add_balance_regression_features,
    build_tabular_preprocessor,
    get_balance_feature_columns,
)
from src.ingestion.bank import load_clean_bank_data
from src.models.registry import load_latest_artifact, save_versioned_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _regression_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    *,
    train_r2: float,
) -> dict[str, float]:
    """Compute RMSE, MAE, R2, and train R2."""
    return {
        "rmse": round(float(root_mean_squared_error(y_true, y_pred)), 2),
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 2),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "train_r2": round(float(train_r2), 4),
    }


def _plot_balance_comparison(
    y_test: np.ndarray,
    best_pred: np.ndarray,
    best_name: str,
    summary_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save RMSE comparison bar chart and actual-vs-predicted scatter plot."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    plot_df = pd.DataFrame(summary_rows)
    axes[0].bar(plot_df["model"], plot_df["rmse"], color=["#4c72b0", "#55a868", "#c44e52"])
    axes[0].set_title("Balance Regression RMSE (Lower is Better)")
    axes[0].set_ylabel("RMSE")
    axes[0].tick_params(axis="x", rotation=12)

    axes[1].scatter(y_test, best_pred, alpha=0.25, s=15)
    max_val = float(max(y_test.max(), best_pred.max()))
    axes[1].plot([0, max_val], [0, max_val], "r--", linewidth=1.5)
    axes[1].set_title(f"Actual vs Predicted Balance ({best_name})")
    axes[1].set_xlabel("Actual Balance")
    axes[1].set_ylabel("Predicted Balance")

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train(
    *,
    mode: str | None = None,
    save_plot: bool = True,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Train Linear Regression baseline vs Gradient Boosting / XGBoost for ``Balance``."""
    settings = get_settings()
    resolved_mode = mode or settings.data_mode
    seed = settings.random_seed

    df_clean = load_clean_bank_data(mode=resolved_mode, drop_identifiers=True, drop_leakage=True)
    df_feat = add_balance_regression_features(df_clean)
    y = df_feat["Balance"].to_numpy(dtype=float)
    x_all = df_feat.drop(columns=["Balance", "Exited"])

    # Guard against any Balance-derived target leakage features
    forbidden = {"Balance", "IsZeroBalance", "BalanceSalaryRatio"}
    leaked = forbidden.intersection(x_all.columns)
    if leaked:
        raise ValueError(f"Balance regression feature matrix contains target leakage: {leaked}")

    x_train, x_test, y_train, y_test = train_test_split(
        x_all, y, test_size=0.2, random_state=seed
    )

    num_base, cat_cols = get_balance_feature_columns(x_train, include_engineered=False)
    num_eng, _ = get_balance_feature_columns(x_train, include_engineered=True)

    candidates: list[tuple[str, str, Pipeline, str]] = [
        (
            "LinearRegression",
            "baseline",
            Pipeline(
                steps=[
                    ("prep", build_tabular_preprocessor(num_base, cat_cols)),
                    ("reg", LinearRegression()),
                ]
            ),
            "Linear baseline on raw bank attributes",
        ),
        (
            "GradientBoosting",
            "improved",
            Pipeline(
                steps=[
                    ("prep", build_tabular_preprocessor(num_eng, cat_cols)),
                    (
                        "reg",
                        GradientBoostingRegressor(
                            n_estimators=150,
                            max_depth=3,
                            learning_rate=0.05,
                            min_samples_leaf=10,
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            "Engineered features + regularized GradientBoostingRegressor",
        ),
        (
            "XGBRegressor",
            "improved",
            Pipeline(
                steps=[
                    ("prep", build_tabular_preprocessor(num_eng, cat_cols)),
                    (
                        "reg",
                        XGBRegressor(
                            n_estimators=150,
                            max_depth=3,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_lambda=2.0,
                            random_state=seed,
                            n_jobs=2,
                        ),
                    ),
                ]
            ),
            "Engineered features + regularized XGBRegressor",
        ),
    ]

    all_results: dict[str, dict[str, float]] = {}
    summary_rows: list[dict[str, Any]] = []
    best_name = ""
    best_rmse = float("inf")
    best_pipe: Pipeline | None = None
    best_metrics: dict[str, float] = {}
    best_pred = np.zeros_like(y_test)

    for model_name, role, pipe, note in candidates:
        t0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        elapsed = time.perf_counter() - t0

        train_pred = np.clip(pipe.predict(x_train), 0.0, None)
        test_pred = np.clip(pipe.predict(x_test), 0.0, None)
        metrics = _regression_metrics(
            y_test,
            test_pred,
            train_r2=float(r2_score(y_train, train_pred)),
        )

        log_experiment(
            data_mode=resolved_mode,
            task="balance",
            model_name=model_name,
            role=role,
            primary_metric_name="rmse",
            primary_metric_value=metrics["rmse"],
            metrics=metrics,
            train_time_sec=elapsed,
            notes=note,
            experiments_dir=experiments_dir,
        )
        all_results[model_name] = metrics
        summary_rows.append({"model": model_name, **metrics})

        if metrics["rmse"] < best_rmse:
            best_rmse = metrics["rmse"]
            best_name = model_name
            best_pipe = pipe
            best_metrics = metrics
            best_pred = test_pred

    if save_plot:
        _plot_balance_comparison(
            y_test,
            best_pred,
            best_name,
            summary_rows,
            settings.figures_dir / "balance_regression.png",
        )

    assert best_pipe is not None
    artifact = {
        "model_name": best_name,
        "pipeline": best_pipe,
        "expected_columns": list(x_train.columns),
    }
    version, version_dir = save_versioned_artifact(
        task="balance",
        artifact=artifact,
        metrics=best_metrics,
        metadata={
            "best_model": best_name,
            "data_mode": resolved_mode,
            "all_models": all_results,
        },
        models_dir=models_dir,
    )

    return {
        "task": "balance",
        "version": version,
        "version_dir": str(version_dir),
        "best_model": best_name,
        "metrics": best_metrics,
        "all_results": all_results,
    }


def predict(
    records: pd.DataFrame | list[dict[str, Any]],
    *,
    artifact: dict[str, Any] | None = None,
    models_dir: Path | None = None,
) -> list[dict[str, Any]]:
    """Predict customer account ``Balance`` (non-negative) for numeric/tabular records."""
    if artifact is None:
        artifact, info = load_latest_artifact("balance", models_dir=models_dir)
        version = info["version"]
    else:
        version = artifact.get("version", "in_memory")

    df = pd.DataFrame(records) if isinstance(records, list) else records.copy()
    for col, default in (
        ("Geography", "France"),
        ("Gender", "Female"),
        ("Satisfaction Score", 3),
        ("Card Type", "GOLD"),
        ("Point Earned", 600),
    ):
        if col not in df.columns:
            df[col] = default

    df_feat = add_balance_regression_features(df)
    preds = np.clip(artifact["pipeline"].predict(df_feat), 0.0, None)
    return [
        {
            "predicted_balance": round(float(val), 2),
            "model_name": artifact["model_name"],
            "model_version": version,
        }
        for val in preds
    ]

