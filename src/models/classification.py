"""Task 2: Pooled Next-5-Trading-Day Direction Classification (LogReg Baseline vs HistGB)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.engineering import STOCK_FEATURE_COLUMNS, chronological_embargo_split
from src.models.registry import save_model_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _clf_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5
) -> dict[str, float]:
    y_pred = (y_prob >= threshold).astype(int)
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
    }


def train(
    pooled_df: pd.DataFrame,
    feature_meta: dict[str, Any],
    mode: str = "full",
    models_dir: Path | None = None,
    results_csv: Path | None = None,
    save_plots: bool = True,
) -> dict[str, Any]:
    """Train pooled LogReg baseline vs HistGradientBoosting classifier with 5-day embargo."""
    split = chronological_embargo_split(pooled_df, embargo_days=5)
    X_tr, y_tr = split.train[STOCK_FEATURE_COLUMNS], split.train["target_up_5d"].to_numpy()
    X_va, y_va = split.val[STOCK_FEATURE_COLUMNS], split.val["target_up_5d"].to_numpy()
    X_te, y_te = split.test[STOCK_FEATURE_COLUMNS], split.test["target_up_5d"].to_numpy()

    # 1. Baseline: Regularized Logistic Regression
    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(C=0.1, max_iter=500, random_state=42)),
        ]
    )
    logreg.fit(X_tr, y_tr)
    lr_tr = _clf_metrics(y_tr, logreg.predict_proba(X_tr)[:, 1])
    lr_va = _clf_metrics(y_va, logreg.predict_proba(X_va)[:, 1])
    lr_te = _clf_metrics(y_te, logreg.predict_proba(X_te)[:, 1])

    # 2. Improved: CPU-only HistGradientBoosting tuned on chronological validation AUC
    best_hgb: HistGradientBoostingClassifier | None = None
    best_hgb_val_auc = -1.0
    best_hgb_params: dict[str, Any] = {}
    for params in [
        {"max_depth": 3, "learning_rate": 0.03, "max_iter": 120},
        {"max_depth": 4, "learning_rate": 0.03, "max_iter": 160},
    ]:
        mdl = HistGradientBoostingClassifier(
            **params,
            l2_regularization=5.0,
            random_state=42,
        )
        mdl.fit(X_tr, y_tr)
        val_auc = float(roc_auc_score(y_va, mdl.predict_proba(X_va)[:, 1]))
        if val_auc > best_hgb_val_auc:
            best_hgb_val_auc = val_auc
            best_hgb = mdl
            best_hgb_params = params

    assert best_hgb is not None
    hgb_tr = _clf_metrics(y_tr, best_hgb.predict_proba(X_tr)[:, 1])
    hgb_va = _clf_metrics(y_va, best_hgb.predict_proba(X_va)[:, 1])
    hgb_te = _clf_metrics(y_te, best_hgb.predict_proba(X_te)[:, 1])

    # Select winner strictly by validation ROC-AUC (never peeking at test!)
    candidates = [
        ("LogisticRegression", logreg, lr_tr, lr_va, lr_te),
        ("HistGradientBoostingClassifier", best_hgb, hgb_tr, hgb_va, hgb_te),
    ]
    winner_name, winner_model, w_tr, w_va, w_te = max(candidates, key=lambda c: c[3]["roc_auc"])

    for name, _, tr_m, va_m, te_m in candidates:
        log_experiment(
            task="classification_direction_5d",
            model_name=name,
            variant="baseline" if name == "LogisticRegression" else "improved",
            mode=mode,
            primary_metric="roc_auc",
            primary_value=te_m["roc_auc"],
            val_primary_value=va_m["roc_auc"],
            train_primary_value=tr_m["roc_auc"],
            details={"train": tr_m, "val": va_m, "test": te_m},
            results_csv=results_csv,
        )

    if save_plots:
        fig_dir = get_settings().docs_dir / "figures"
        fig_dir.mkdir(parents=True, exist_ok=True)
        plot_df = pd.DataFrame(
            [
                {
                    "Model": "LogReg (Base)",
                    "Accuracy": lr_te["accuracy"],
                    "F1": lr_te["f1"],
                    "ROC-AUC": lr_te["roc_auc"],
                },
                {
                    "Model": "HistGB",
                    "Accuracy": hgb_te["accuracy"],
                    "F1": hgb_te["f1"],
                    "ROC-AUC": hgb_te["roc_auc"],
                },
            ]
        ).set_index("Model")
        ax = plot_df.plot(
            kind="bar", figsize=(9, 4.5), rot=0, color=["#5dade2", "#58d68d", "#2e86c1"]
        )
        ax.axhline(0.5, color="red", linestyle="--", linewidth=1, label="Random (0.50)")
        ax.set_ylim(0.0, 1.0)
        ax.set_title(f"Next-5-Day Direction Classification — Test Metrics ({mode} mode)")
        ax.set_ylabel("Score")
        ax.legend(loc="lower right")
        plt.tight_layout()
        ax.get_figure().savefig(fig_dir / "classification_comparison.png", dpi=150)
        plt.close(ax.get_figure())

    artifact = {
        "model": winner_model,
        "model_name": winner_name,
        "feature_columns": STOCK_FEATURE_COLUMNS,
        "sector_to_code": feature_meta.get("sector_to_code", {}),
    }
    metrics = {
        "selected_model": winner_name,
        "logreg_test": lr_te,
        "hgb_test": hgb_te,
        "winner_train": w_tr,
        "winner_val": w_va,
        "winner_test": w_te,
    }
    metadata = {
        "mode": mode,
        "model_name": winner_name,
        "hgb_params": best_hgb_params,
        "embargo_days": split.embargo_days,
        "train_dates": split.train_dates,
        "val_dates": split.val_dates,
        "test_dates": split.test_dates,
        "feature_columns": STOCK_FEATURE_COLUMNS,
        "liquidity_filter": feature_meta.get("liquidity_filter", {}),
    }
    version_dir = save_model_artifact(
        "classification", artifact, metrics, metadata, models_dir=models_dir
    )
    return {"version_dir": str(version_dir), "metrics": metrics}


def predict(artifact: dict[str, Any], features_df: pd.DataFrame) -> pd.DataFrame:
    """Predict probability of next-5-day upward move and binary direction label."""
    cols = artifact["feature_columns"]
    X = features_df[cols].astype(float)
    probs = artifact["model"].predict_proba(X)[:, 1]
    return pd.DataFrame(
        {
            "prob_up_5d": np.round(probs, 6),
            "predicted_direction": np.where(probs >= 0.5, "UP", "DOWN"),
        }
    )
