"""Ingestion and cleaning for the UCI Online Retail transaction dataset."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from src.config import get_settings

REQUIRED_RETAIL_COLUMNS: tuple[str, ...] = (
    "InvoiceNo",
    "StockCode",
    "Description",
    "Quantity",
    "InvoiceDate",
    "UnitPrice",
    "CustomerID",
    "Country",
)


def load_raw_retail_data(
    path: Path | None = None,
    mode: str | None = None,
) -> pd.DataFrame:
    """Load the raw Online Retail CSV using Latin-1 encoding (with UTF-8 fallback).

    Args:
        path: Optional explicit CSV path. Overrides ``mode`` when provided.
        mode: Dataset mode ('raw' or 'sample'). Defaults to configured ``DATA_MODE``.

    Returns:
        Raw DataFrame with ``InvoiceNo`` and ``StockCode`` preserved as strings.
    """
    settings = get_settings()
    csv_path = path or settings.online_retail_path(mode)
    if not csv_path.exists():
        raise FileNotFoundError(
            f"Online Retail dataset not found at {csv_path}. "
            "See data/README.md for download instructions or use DATA_MODE=sample."
        )

    dtype_map = {"InvoiceNo": str, "StockCode": str, "Description": str, "Country": str}
    try:
        df = pd.read_csv(csv_path, encoding="utf-8-sig", dtype=dtype_map)
    except UnicodeDecodeError:
        df = pd.read_csv(csv_path, encoding="latin-1", dtype=dtype_map)

    missing_cols = [col for col in REQUIRED_RETAIL_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"Online Retail CSV is missing required columns: {missing_cols}")
    return df


def clean_retail_data(
    df: pd.DataFrame,
    *,
    country: str | None = None,
) -> pd.DataFrame:
    """Clean Online Retail transactions for RFM, association rules, and CF.

    Cleaning steps:
    1. Strip whitespace from string columns.
    2. Drop rows missing ``CustomerID`` or ``Description``.
    3. Remove cancelled invoices (``InvoiceNo`` starting with ``C``).
    4. Filter to strictly positive ``Quantity`` and ``UnitPrice``.
    5. Normalize ``CustomerID`` to clean integer strings (e.g. ``"17850"``).
    6. Parse ``InvoiceDate`` to datetime and compute ``TotalPrice``.
    7. Drop exact duplicate rows and optionally filter to a single ``country``.
    """
    cleaned = df.copy()

    for col in ("InvoiceNo", "StockCode", "Description", "Country"):
        cleaned[col] = cleaned[col].astype("string").str.strip()

    cleaned = cleaned.dropna(subset=["CustomerID", "Description", "InvoiceNo", "StockCode"])
    cleaned = cleaned[cleaned["Description"] != ""]

    # Exclude cancelled invoices (prefix 'C')
    cleaned = cleaned[~cleaned["InvoiceNo"].str.upper().str.startswith("C")]

    cleaned["Quantity"] = pd.to_numeric(cleaned["Quantity"], errors="coerce")
    cleaned["UnitPrice"] = pd.to_numeric(cleaned["UnitPrice"], errors="coerce")
    cleaned = cleaned.dropna(subset=["Quantity", "UnitPrice"])
    cleaned = cleaned[(cleaned["Quantity"] > 0) & (cleaned["UnitPrice"] > 0)]

    # Normalize CustomerID (handles both float-like '17850.0' and string '17850')
    customer_numeric = pd.to_numeric(cleaned["CustomerID"], errors="coerce")
    cleaned = cleaned[customer_numeric.notna()].copy()
    cleaned["CustomerID"] = customer_numeric[customer_numeric.notna()].astype("int64").astype(str)

    cleaned["InvoiceDate"] = pd.to_datetime(
        cleaned["InvoiceDate"],
        format="mixed",
        errors="coerce",
    )
    cleaned = cleaned.dropna(subset=["InvoiceDate"])

    cleaned = cleaned.drop_duplicates()
    cleaned["Quantity"] = cleaned["Quantity"].astype(int)
    cleaned["TotalPrice"] = (cleaned["Quantity"] * cleaned["UnitPrice"]).round(4)

    if country is not None:
        cleaned = cleaned[cleaned["Country"] == country]

    return cleaned.reset_index(drop=True)


def load_clean_retail_data(
    path: Path | None = None,
    mode: str | None = None,
    *,
    country: str | None = None,
) -> pd.DataFrame:
    """Convenience wrapper that loads and cleans the Online Retail dataset."""
    raw = load_raw_retail_data(path=path, mode=mode)
    return clean_retail_data(raw, country=country)


def retail_quality_report(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Return a structured data-quality summary for raw Online Retail data."""
    invoice_str = df_raw["InvoiceNo"].astype(str).str.strip()
    qty = pd.to_numeric(df_raw["Quantity"], errors="coerce")
    price = pd.to_numeric(df_raw["UnitPrice"], errors="coerce")

    return {
        "rows": int(len(df_raw)),
        "columns": int(df_raw.shape[1]),
        "duplicate_rows": int(df_raw.duplicated().sum()),
        "missing_customer_id": int(df_raw["CustomerID"].isna().sum()),
        "missing_description": int(df_raw["Description"].isna().sum()),
        "cancelled_invoices": int(invoice_str.str.upper().str.startswith("C").sum()),
        "nonpositive_quantity": int((qty <= 0).sum()),
        "nonpositive_unit_price": int((price <= 0).sum()),
        "unique_countries": int(df_raw["Country"].nunique(dropna=True)),
        "top_5_countries": {
            str(k): int(v) for k, v in df_raw["Country"].value_counts().head(5).items()
        },
    }
