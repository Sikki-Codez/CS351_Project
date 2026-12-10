"""Feature engineering and preprocessing pipelines for Bank Customer Churn."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

BANK_BASE_NUMERIC_COLS: tuple[str, ...] = (
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
)

BANK_EXTRA_NUMERIC_COLS: tuple[str, ...] = (
    "Satisfaction Score",
    "Point Earned",
)

BANK_CATEGORICAL_COLS: tuple[str, ...] = (
    "Geography",
    "Gender",
    "Card Type",
)

BALANCE_REGRESSION_NUMERIC_COLS: tuple[str, ...] = (
    "CreditScore",
    "Age",
    "Tenure",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
)


def add_bank_churn_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain-engineered financial ratios for churn classification.

    All engineered features are strictly derived from customer attributes
    known before churn (zero target leakage).
    """
    out = df.copy()
    salary_safe = out["EstimatedSalary"].replace(0, np.nan).fillna(1.0)
    out["BalanceSalaryRatio"] = (out["Balance"] / salary_safe).clip(0.0, 20.0)
    out["IsZeroBalance"] = (out["Balance"] == 0).astype(int)
    out["TenureByAge"] = out["Tenure"] / out["Age"].clip(lower=18)
    out["ProductsPerTenure"] = out["NumOfProducts"] / (out["Tenure"] + 1.0)
    out["ActiveWithCard"] = (out["IsActiveMember"] * out["HasCrCard"]).astype(int)
    return out


def add_balance_regression_features(df: pd.DataFrame) -> pd.DataFrame:
    """Create domain features for predicting customer ``Balance``."""
    out = df.copy()
    out["TenureByAge"] = out["Tenure"] / out["Age"].clip(lower=18)
    out["CreditAgeRatio"] = out["CreditScore"] / out["Age"].clip(lower=18)
    out["ProductsPerTenure"] = out["NumOfProducts"] / (out["Tenure"] + 1.0)
    out["ActiveSenior"] = ((out["Age"] >= 40) & (out["IsActiveMember"] == 1)).astype(int)
    return out


def get_churn_feature_columns(
    df: pd.DataFrame,
    *,
    include_engineered: bool = True,
    include_leakage: bool = False,
) -> tuple[list[str], list[str]]:
    """Return ``(numeric_cols, categorical_cols)`` present in ``df`` for churn."""
    numeric = [c for c in BANK_BASE_NUMERIC_COLS if c in df.columns]
    numeric.extend(c for c in BANK_EXTRA_NUMERIC_COLS if c in df.columns)
    if include_engineered:
        for col in (
            "BalanceSalaryRatio",
            "IsZeroBalance",
            "TenureByAge",
            "ProductsPerTenure",
            "ActiveWithCard",
        ):
            if col in df.columns:
                numeric.append(col)
    if include_leakage and "Complain" in df.columns:
        numeric.append("Complain")

    categorical = [c for c in BANK_CATEGORICAL_COLS if c in df.columns]
    return numeric, categorical


def get_balance_feature_columns(
    df: pd.DataFrame,
    *,
    include_engineered: bool = True,
) -> tuple[list[str], list[str]]:
    """Return ``(numeric_cols, categorical_cols)`` present in ``df`` for balance regression."""
    numeric = [c for c in BALANCE_REGRESSION_NUMERIC_COLS if c in df.columns]
    numeric.extend(c for c in BANK_EXTRA_NUMERIC_COLS if c in df.columns)
    if include_engineered:
        for col in ("TenureByAge", "CreditAgeRatio", "ProductsPerTenure", "ActiveSenior"):
            if col in df.columns:
                numeric.append(col)
    categorical = [c for c in BANK_CATEGORICAL_COLS if c in df.columns]
    return numeric, categorical


def build_tabular_preprocessor(
    numeric_cols: list[str],
    categorical_cols: list[str],
) -> ColumnTransformer:
    """Build a scikit-learn ColumnTransformer with median imputation, scaling, and OHE."""
    numeric_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    transformers: list[tuple[str, Any, list[str]]] = [("num", numeric_pipe, numeric_cols)]
    if categorical_cols:
        transformers.append(("cat", categorical_pipe, categorical_cols))

    return ColumnTransformer(transformers=transformers, remainder="drop")


def get_bank_clustering_features(df: pd.DataFrame) -> pd.DataFrame:
    """Select clean numeric customer attributes for KMeans clustering and PCA."""
    cols = [c for c in BANK_BASE_NUMERIC_COLS if c in df.columns]
    return df[cols].astype(float).copy()
