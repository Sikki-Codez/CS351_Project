"""Feature builders for Online Retail: RFM, invoice baskets, and CF matrices."""

from __future__ import annotations

import pandas as pd

NON_PRODUCT_STOCK_CODES: frozenset[str] = frozenset(
    {"POST", "DOT", "M", "BANK CHARGES", "PADS", "C2", "D", "CRUK"}
)


def filter_product_lines(df: pd.DataFrame) -> pd.DataFrame:
    """Remove non-merchandise service/postage fee codes before basket/CF modeling."""
    codes = df["StockCode"].astype(str).str.strip().str.upper()
    return df[~codes.isin(NON_PRODUCT_STOCK_CODES)].copy()


def build_rfm_table(df: pd.DataFrame) -> pd.DataFrame:
    """Compute Recency (days), Frequency (invoices), and Monetary (spend) per customer."""
    snapshot_date = df["InvoiceDate"].max() + pd.Timedelta(days=1)
    rfm = (
        df.groupby("CustomerID")
        .agg(
            Recency=("InvoiceDate", lambda s: int((snapshot_date - s.max()).days)),
            Frequency=("InvoiceNo", "nunique"),
            Monetary=("TotalPrice", "sum"),
        )
        .reset_index()
    )
    rfm["Monetary"] = rfm["Monetary"].round(2)
    return rfm


def build_basket_matrix(
    df: pd.DataFrame,
    *,
    use_description: bool = True,
    max_items: int | None = 150,
) -> pd.DataFrame:
    """Build a boolean ``InvoiceNo x Item`` transaction matrix for association rules.

    Filtering to the top ``max_items`` most frequent items keeps Apriori and
    FP-Growth fast and memory-safe across both sample and full datasets.
    """
    filtered = filter_product_lines(df)
    item_col = "Description" if use_description else "StockCode"

    if max_items is not None:
        top_items = filtered[item_col].value_counts().head(max_items).index
        filtered = filtered[filtered[item_col].isin(top_items)]

    basket = (
        filtered.groupby(["InvoiceNo", item_col])["Quantity"]
        .sum()
        .unstack(fill_value=0)
        .gt(0)
    )
    return basket


def build_customer_item_matrix(df: pd.DataFrame) -> pd.DataFrame:
    """Build a ``CustomerID x StockCode`` purchase-quantity matrix for CF."""
    filtered = filter_product_lines(df)
    matrix = (
        filtered.groupby(["CustomerID", "StockCode"])["Quantity"]
        .sum()
        .unstack(fill_value=0.0)
        .astype(float)
    )
    return matrix

