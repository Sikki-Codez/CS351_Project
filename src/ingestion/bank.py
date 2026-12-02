"""Ingestion, cleaning, and leakage auditing for the Bank Customer Churn dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import BANK_IDENTIFIER_COLS, BANK_LEAKAGE_COLS, get_settings

REQUIRED_BANK_COLUMNS: tuple[str, ...] = (
    "CreditScore",
    "Geography",
    "Gender",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
)

NUMERIC_BANK_COLUMNS: tuple[str, ...] = (
    "CreditScore",
    "Age",
    "Tenure",
    "Balance",
    "NumOfProducts",
    "HasCrCard",
    "IsActiveMember",
    "EstimatedSalary",
    "Exited",
    "Complain",
    "Satisfaction Score",
    "Point Earned",
)

CATEGORICAL_BANK_COLUMNS: tuple[str, ...] = ("Geography", "Gender", "Card Type")


def load_raw_bank_data(
    path: Path | None = None,
    mode: str | None = None,
) -> pd.DataFrame:
    """Load the raw Bank Customer Churn CSV and validate required columns.

    Args:
        path: Optional explicit CSV path. Overrides ``mode`` when provided.
        mode: Dataset mode ('raw' or 'sample'). Defaults to configured ``DATA_MODE``.

    Returns:
        Raw DataFrame as stored on disk.
    """
    settings = get_settings()
    csv_path = path or settings.bank_churn_path(mode)
    if not csv_path.exists():
        raise FileNotFoundError(f"Bank churn dataset not found at {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing_cols = [col for col in REQUIRED_BANK_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Bank churn CSV is missing required columns: {missing_cols}")
    return df


def clean_bank_data(
    df: pd.DataFrame,
    *,
    drop_identifiers: bool = True,
    drop_leakage: bool = True,
) -> pd.DataFrame:
    """Clean bank churn records for downstream modeling.

    Args:
        df: Raw bank churn DataFrame.
        drop_identifiers: Drop ``RowNumber``, ``CustomerId``, and ``Surname``.
        drop_leakage: Drop ``Complain`` (99.86% target leakage with ``Exited``).

    Returns:
        Cleaned copy of the DataFrame with consistent dtypes.
    """
    cleaned = df.copy()

    for col in CATEGORICAL_BANK_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = cleaned[col].astype(str).str.strip()

    for col in NUMERIC_BANK_COLUMNS:
        if col in cleaned.columns:
            cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")

    cols_to_drop: list[str] = []
    if drop_identifiers:
        cols_to_drop.extend(col for col in BANK_IDENTIFIER_COLS if col in cleaned.columns)
    if drop_leakage:
        cols_to_drop.extend(col for col in BANK_LEAKAGE_COLS if col in cleaned.columns)

    if cols_to_drop:
        cleaned = cleaned.drop(columns=cols_to_drop)

    cleaned = cleaned.dropna(subset=list(REQUIRED_BANK_COLUMNS)).drop_duplicates()
    cleaned["Exited"] = cleaned["Exited"].astype(int)
    cleaned["HasCrCard"] = cleaned["HasCrCard"].astype(int)
    cleaned["IsActiveMember"] = cleaned["IsActiveMember"].astype(int)
    cleaned["NumOfProducts"] = cleaned["NumOfProducts"].astype(int)
    cleaned["Tenure"] = cleaned["Tenure"].astype(int)
    return cleaned.reset_index(drop=True)


def load_clean_bank_data(
    path: Path | None = None,
    mode: str | None = None,
    *,
    drop_identifiers: bool = True,
    drop_leakage: bool = True,
) -> pd.DataFrame:
    """Convenience wrapper that loads and cleans the bank churn dataset."""
    raw = load_raw_bank_data(path=path, mode=mode)
    return clean_bank_data(
        raw,
        drop_identifiers=drop_identifiers,
        drop_leakage=drop_leakage,
    )


def audit_bank_leakage(df: pd.DataFrame) -> pd.DataFrame:
    """Audit extra columns for potential target leakage against ``Exited``.

    Evaluates ``Complain``, ``Satisfaction Score``, ``Card Type``, and
    ``Point Earned`` using Pearson correlation (for numeric columns) and
    churn-rate spread across distinct values/bins.
    """
    candidate_cols = [
        col
        for col in ("Complain", "Satisfaction Score", "Card Type", "Point Earned")
        if col in df.columns
    ]
    rows: list[dict[str, Any]] = []
    target = pd.to_numeric(df["Exited"], errors="coerce")

    for col in candidate_cols:
        series = df[col]
        is_numeric = pd.api.types.is_numeric_dtype(series)
        if is_numeric:
            corr = float(series.corr(target))
            if series.nunique() <= 10:
                group_rates = target.groupby(series).mean()
            else:
                bins = pd.qcut(series, q=5, duplicates="drop")
                group_rates = target.groupby(bins, observed=False).mean()
        else:
            corr = float(np.nan)
            group_rates = target.groupby(series.astype(str)).mean()

        rate_min = float(group_rates.min())
        rate_max = float(group_rates.max())
        rate_spread = rate_max - rate_min
        leakage_flag = rate_spread > 0.5 or (not np.isnan(corr) and abs(corr) > 0.5)

        rows.append(
            {
                "column": col,
                "dtype": str(series.dtype),
                "nunique": int(series.nunique()),
                "pearson_corr_with_exited": round(corr, 4) if not np.isnan(corr) else None,
                "min_group_churn_rate": round(rate_min, 4),
                "max_group_churn_rate": round(rate_max, 4),
                "churn_rate_spread": round(rate_spread, 4),
                "potential_leakage": bool(leakage_flag),
            }
        )

    return pd.DataFrame(rows)


def bank_quality_report(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Return a structured data-quality summary for raw bank churn data."""
    report: dict[str, Any] = {
        "rows": int(len(df_raw)),
        "columns": int(df_raw.shape[1]),
        "duplicate_rows": int(df_raw.duplicated().sum()),
        "missing_values": {
            col: int(cnt) for col, cnt in df_raw.isna().sum().items() if int(cnt) > 0
        },
        "exited_counts": {str(k): int(v) for k, v in df_raw["Exited"].value_counts().items()},
        "exited_rate": round(float(df_raw["Exited"].mean()), 4),
        "zero_balance_count": int((df_raw["Balance"] == 0).sum()),
        "zero_balance_rate": round(float((df_raw["Balance"] == 0).mean()), 4),
    }
    if "Complain" in df_raw.columns:
        agreement = float((df_raw["Complain"] == df_raw["Exited"]).mean())
        report["complain_exited_agreement"] = round(agreement, 4)
    return report
