"""Bank customer churn classification (baseline, trees, Keras ANN, leakage audit).

Models compared on the same stratified train/test split (``RANDOM_SEED=42``):
1. Baseline: Logistic Regression (``class_weight="balanced"``)
2. Improved (Tree): Random Forest (``class_weight="balanced"``)
3. Improved (Boosting): XGBoost (``scale_pos_weight`` for class imbalance)
4. Improved (Neural): Small Keras ANN using ``tensorflow-cpu`` with class weights
5. Documented Leakage Ablation: Logistic Regression & XGBoost *with* ``Complain``
   (logged for comparison only; NEVER promoted to ``latest``).
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from xgboost import XGBClassifier

from src.config import get_settings
from src.evaluation.experiment_logger import log_experiment
from src.features.bank_features import (
    add_bank_churn_features,
    build_tabular_preprocessor,
    get_churn_feature_columns,
)
from src.ingestion.bank import load_clean_bank_data
from src.models.registry import load_latest_artifact, save_versioned_artifact

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402


def _classification_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    y_prob: np.ndarray,
    *,
    train_roc_auc: float,
) -> dict[str, float]:
    """Compute standard binary classification metrics plus train ROC-AUC."""
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "roc_auc": round(float(roc_auc_score(y_true, y_prob)), 4),
        "train_roc_auc": round(float(train_roc_auc), 4),
    }


def _train_keras_ann(
    x_train_proc: np.ndarray,
    y_train: np.ndarray,
    x_test_proc: np.ndarray,
    y_test: np.ndarray,
    *,
    epochs: int,
    seed: int,
) -> tuple[Any, dict[str, float], np.ndarray]:
    """Train a compact CPU Keras MLP with class weights and early stopping."""
    os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
    import tensorflow as tf

    tf.keras.utils.set_random_seed(seed)

    n_neg = max(int((y_train == 0).sum()), 1)
    n_pos = max(int((y_train == 1).sum()), 1)
    total = n_neg + n_pos
    class_weight = {0: total / (2.0 * n_neg), 1: total / (2.0 * n_pos)}

    model = tf.keras.Sequential(
        [
            tf.keras.layers.Input(shape=(x_train_proc.shape[1],)),
            tf.keras.layers.Dense(32, activation="relu"),
            tf.keras.layers.Dropout(0.2),
            tf.keras.layers.Dense(16, activation="relu"),
            tf.keras.layers.Dropout(0.1),
            tf.keras.layers.Dense(1, activation="sigmoid"),
        ]
    )
    model.compile(
        optimizer=tf.keras.optimizers.Adam(learning_rate=3e-3),
        loss="binary_crossentropy",
        metrics=["accuracy"],
    )
    early_stop = tf.keras.callbacks.EarlyStopping(
        monitor="val_loss",
        patience=3,
        restore_best_weights=True,
    )
    x_tr_f32 = np.asarray(x_train_proc, dtype=np.float32)
    x_te_f32 = np.asarray(x_test_proc, dtype=np.float32)
    y_tr_f32 = np.asarray(y_train, dtype=np.float32)
    model.fit(
        x_tr_f32,
        y_tr_f32,
        validation_split=0.15,
        epochs=epochs,
        batch_size=256,
        class_weight=class_weight,
        callbacks=[early_stop],
        verbose=0,
    )

    train_prob = model.predict(x_tr_f32, batch_size=512, verbose=0).ravel()
    test_prob = model.predict(x_te_f32, batch_size=512, verbose=0).ravel()
    test_pred = (test_prob >= 0.5).astype(int)
    metrics = _classification_metrics(
        y_test,
        test_pred,
        test_prob,
        train_roc_auc=float(roc_auc_score(y_train, train_prob)),
    )
    return model, metrics, test_prob


def _plot_churn_comparison(
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]],
    summary_rows: list[dict[str, Any]],
    output_path: Path,
) -> None:
    """Save ROC curve overlay and F1/ROC-AUC comparison bar chart."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for label, (fpr, tpr, auc_val) in roc_curves.items():
        axes[0].plot(fpr, tpr, linewidth=2, label=f"{label} (AUC={auc_val:.3f})")
    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.5)
    axes[0].set_title("Churn Classification ROC Curves (Leakage-Free)")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")

    plot_df = pd.DataFrame(summary_rows)
    x_pos = np.arange(len(plot_df))
    width = 0.35
    axes[1].bar(x_pos - width / 2, plot_df["roc_auc"], width, label="ROC-AUC")
    axes[1].bar(x_pos + width / 2, plot_df["f1"], width, label="F1 Score")
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels(plot_df["model"], rotation=15, ha="right")
    axes[1].set_ylim(0.0, 1.05)
    axes[1].set_title("Leakage-Free Model Comparison (Test Set)")
    axes[1].set_ylabel("Score")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(output_path, dpi=150)
    plt.close(fig)


def train(
    *,
    mode: str | None = None,
    ann_epochs: int | None = None,
    run_leakage_ablation: bool = True,
    save_plot: bool = True,
    models_dir: Path | None = None,
    experiments_dir: Path | None = None,
) -> dict[str, Any]:
    """Train baseline, improved tree, and Keras ANN churn classifiers.

    Promotes the highest test ROC-AUC leakage-free model to ``models/churn/latest.json``.
    """
    settings = get_settings()
    resolved_mode = mode or settings.data_mode
    seed = settings.random_seed
    epochs = ann_epochs if ann_epochs is not None else (25 if resolved_mode == "raw" else 5)

    # Load leakage-free bank data and engineer features
    df_clean = load_clean_bank_data(mode=resolved_mode, drop_identifiers=True, drop_leakage=True)
    df_feat = add_bank_churn_features(df_clean)
    y = df_feat["Exited"].to_numpy()
    x_all = df_feat.drop(columns=["Exited"])

    x_train, x_test, y_train, y_test = train_test_split(
        x_all,
        y,
        test_size=0.2,
        random_state=seed,
        stratify=y,
    )

    num_base, cat_cols = get_churn_feature_columns(x_train, include_engineered=False)
    num_eng, _ = get_churn_feature_columns(x_train, include_engineered=True)

    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))

    candidates: list[tuple[str, str, Pipeline, str]] = [
        (
            "LogisticRegression",
            "baseline",
            Pipeline(
                steps=[
                    ("prep", build_tabular_preprocessor(num_base, cat_cols)),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=1000,
                            class_weight="balanced",
                            random_state=seed,
                        ),
                    ),
                ]
            ),
            "Leakage-free baseline with balanced class weights",
        ),
        (
            "RandomForest",
            "improved",
            Pipeline(
                steps=[
                    ("prep", build_tabular_preprocessor(num_eng, cat_cols)),
                    (
                        "clf",
                        RandomForestClassifier(
                            n_estimators=200,
                            max_depth=8,
                            min_samples_leaf=5,
                            class_weight="balanced",
                            random_state=seed,
                            n_jobs=-1,
                        ),
                    ),
                ]
            ),
            "Engineered features + regularized RF with balanced weights",
        ),
        (
            "XGBoost",
            "improved",
            Pipeline(
                steps=[
                    ("prep", build_tabular_preprocessor(num_eng, cat_cols)),
                    (
                        "clf",
                        XGBClassifier(
                            n_estimators=200,
                            max_depth=4,
                            learning_rate=0.05,
                            subsample=0.8,
                            colsample_bytree=0.8,
                            reg_lambda=2.0,
                            scale_pos_weight=pos_weight,
                            eval_metric="logloss",
                            random_state=seed,
                            n_jobs=2,
                        ),
                    ),
                ]
            ),
            "Engineered features + regularized XGBoost with scale_pos_weight",
        ),
    ]

    all_results: dict[str, dict[str, Any]] = {}
    roc_curves: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    summary_rows: list[dict[str, Any]] = []

    best_name = ""
    best_auc = -1.0
    best_artifact: dict[str, Any] | None = None
    best_metrics: dict[str, float] = {}

    for model_name, role, pipe, note in candidates:
        t0 = time.perf_counter()
        pipe.fit(x_train, y_train)
        elapsed = time.perf_counter() - t0

        train_prob = pipe.predict_proba(x_train)[:, 1]
        test_prob = pipe.predict_proba(x_test)[:, 1]
        test_pred = (test_prob >= 0.5).astype(int)
        metrics = _classification_metrics(
            y_test,
            test_pred,
            test_prob,
            train_roc_auc=float(roc_auc_score(y_train, train_prob)),
        )

        log_experiment(
            data_mode=resolved_mode,
            task="churn",
            model_name=model_name,
            role=role,
            primary_metric_name="roc_auc",
            primary_metric_value=metrics["roc_auc"],
            metrics=metrics,
            train_time_sec=elapsed,
            notes=note,
            experiments_dir=experiments_dir,
        )
        all_results[model_name] = metrics
        fpr, tpr, _ = roc_curve(y_test, test_prob)
        roc_curves[model_name] = (fpr, tpr, metrics["roc_auc"])
        summary_rows.append({"model": model_name, **metrics})

        if metrics["roc_auc"] > best_auc:
            best_auc = metrics["roc_auc"]
            best_name = model_name
            best_metrics = metrics
            best_artifact = {
                "model_type": "sklearn_pipeline",
                "model_name": model_name,
                "pipeline": pipe,
                "expected_columns": list(x_train.columns),
            }

    # Additional neural model: compact Keras ANN (tensorflow-cpu)
    t0 = time.perf_counter()
    ann_prep = build_tabular_preprocessor(num_eng, cat_cols)
    x_train_ann = ann_prep.fit_transform(x_train)
    x_test_ann = ann_prep.transform(x_test)
    ann_model, ann_metrics, ann_prob = _train_keras_ann(
        x_train_ann,
        y_train,
        x_test_ann,
        y_test,
        epochs=epochs,
        seed=seed,
    )
    ann_elapsed = time.perf_counter() - t0
    log_experiment(
        data_mode=resolved_mode,
        task="churn",
        model_name="KerasANN",
        role="improved_neural",
        primary_metric_name="roc_auc",
        primary_metric_value=ann_metrics["roc_auc"],
        metrics=ann_metrics,
        train_time_sec=ann_elapsed,
        notes=f"tensorflow-cpu MLP (32-16-1, epochs={epochs}, class_weight)",
        experiments_dir=experiments_dir,
    )
    all_results["KerasANN"] = ann_metrics
    fpr, tpr, _ = roc_curve(y_test, ann_prob)
    roc_curves["KerasANN"] = (fpr, tpr, ann_metrics["roc_auc"])
    summary_rows.append({"model": "KerasANN", **ann_metrics})

    if ann_metrics["roc_auc"] > best_auc:
        best_auc = ann_metrics["roc_auc"]
        best_name = "KerasANN"
        best_metrics = ann_metrics
        best_artifact = {
            "model_type": "keras_ann",
            "model_name": "KerasANN",
            "preprocessor": ann_prep,
            "keras_weights": ann_model.get_weights(),
            "keras_config": ann_model.to_json(),
            "expected_columns": list(x_train.columns),
        }

    # Documented leakage ablation experiment (with Complain included — NOT saved as latest)
    if run_leakage_ablation:
        df_leaky = load_clean_bank_data(
            mode=resolved_mode,
            drop_identifiers=True,
            drop_leakage=False,
        )
        if "Complain" in df_leaky.columns:
            df_leaky = add_bank_churn_features(df_leaky)
            yl = df_leaky["Exited"].to_numpy()
            xl = df_leaky.drop(columns=["Exited"])
            xl_tr, xl_te, yl_tr, yl_te = train_test_split(
                xl, yl, test_size=0.2, random_state=seed, stratify=yl
            )
            l_num, l_cat = get_churn_feature_columns(
                xl_tr, include_engineered=True, include_leakage=True
            )
            leaky_models = [
                (
                    "LogisticRegression (+Complain LEAK)",
                    LogisticRegression(max_iter=1000, class_weight="balanced", random_state=seed),
                ),
                (
                    "XGBoost (+Complain LEAK)",
                    XGBClassifier(
                        n_estimators=100,
                        max_depth=4,
                        learning_rate=0.05,
                        eval_metric="logloss",
                        random_state=seed,
                        n_jobs=2,
                    ),
                ),
            ]
            for l_name, estimator in leaky_models:
                t0 = time.perf_counter()
                l_pipe = Pipeline(
                    steps=[("prep", build_tabular_preprocessor(l_num, l_cat)), ("clf", estimator)]
                )
                l_pipe.fit(xl_tr, yl_tr)
                l_elapsed = time.perf_counter() - t0
                l_tr_prob = l_pipe.predict_proba(xl_tr)[:, 1]
                l_te_prob = l_pipe.predict_proba(xl_te)[:, 1]
                l_te_pred = (l_te_prob >= 0.5).astype(int)
                l_metrics = _classification_metrics(
                    yl_te,
                    l_te_pred,
                    l_te_prob,
                    train_roc_auc=float(roc_auc_score(yl_tr, l_tr_prob)),
                )
                log_experiment(
                    data_mode=resolved_mode,
                    task="churn",
                    model_name=l_name,
                    role="ablation_leakage",
                    primary_metric_name="roc_auc",
                    primary_metric_value=l_metrics["roc_auc"],
                    metrics=l_metrics,
                    train_time_sec=l_elapsed,
                    notes="Target leakage ablation (Complain=99.86% agreement; NOT deployed)",
                    experiments_dir=experiments_dir,
                )
                all_results[l_name] = l_metrics

    if save_plot:
        _plot_churn_comparison(
            roc_curves,
            summary_rows,
            settings.figures_dir / "churn_model_comparison.png",
        )

    assert best_artifact is not None
    version, version_dir = save_versioned_artifact(
        task="churn",
        artifact=best_artifact,
        metrics=best_metrics,
        metadata={
            "best_model": best_name,
            "data_mode": resolved_mode,
            "all_models": all_results,
        },
        models_dir=models_dir,
    )

    return {
        "task": "churn",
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
    """Predict churn probability and binary label for one or more customer records."""
    if artifact is None:
        artifact, info = load_latest_artifact("churn", models_dir=models_dir)
        version = info["version"]
    else:
        version = artifact.get("version", "in_memory")

    df = pd.DataFrame(records) if isinstance(records, list) else records.copy()
    # Provide safe defaults for optional extra columns if omitted in API payloads
    for col, default in (
        ("Satisfaction Score", 3),
        ("Card Type", "GOLD"),
        ("Point Earned", 600),
    ):
        if col not in df.columns:
            df[col] = default

    df_feat = add_bank_churn_features(df)

    if artifact["model_type"] == "keras_ann":
        import tensorflow as tf

        model = tf.keras.models.model_from_json(artifact["keras_config"])
        model.set_weights(artifact["keras_weights"])
        x_proc = artifact["preprocessor"].transform(df_feat)
        probs = model.predict(x_proc, verbose=0).ravel()
    else:
        probs = artifact["pipeline"].predict_proba(df_feat)[:, 1]

    preds = (probs >= 0.5).astype(int)
    return [
        {
            "churn_prediction": int(pred),
            "churn_probability": round(float(prob), 4),
            "model_name": artifact["model_name"],
            "model_version": version,
        }
        for pred, prob in zip(preds, probs, strict=True)
    ]
