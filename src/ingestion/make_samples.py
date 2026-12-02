"""Reproducible generator for lightweight sample datasets in ``data/sample/``.

Run from the repository root:
    python -m src.ingestion.make_samples
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import get_settings
from src.ingestion.bank import load_raw_bank_data
from src.ingestion.kse100 import load_raw_kse100_data
from src.ingestion.retail import load_raw_retail_data

logger = logging.getLogger(__name__)


def make_bank_sample(
    df_raw: pd.DataFrame,
    n_rows: int = 1000,
    seed: int = 42,
) -> pd.DataFrame:
    """Create a stratified sample of bank churn records preserving ``Exited`` balance."""
    if len(df_raw) <= n_rows:
        return df_raw.copy()

    fractions = df_raw["Exited"].value_counts(normalize=True)
    parts: list[pd.DataFrame] = []
    remaining = n_rows
    classes = list(fractions.index)

    for idx, cls in enumerate(classes):
        cls_df = df_raw[df_raw["Exited"] == cls]
        take = remaining if idx == len(classes) - 1 else int(round(n_rows * fractions[cls]))
        take = min(take, len(cls_df))
        parts.append(cls_df.sample(n=take, random_state=seed))
        remaining -= take

    sample = pd.concat(parts, ignore_index=True)
    return sample.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def make_retail_sample(
    df_raw: pd.DataFrame,
    country: str = "Germany",
    target_rows: int = 5000,
    seed: int = 42,
) -> pd.DataFrame:
    """Sample ~``target_rows`` from a single country by whole invoices.

    Sampling complete invoices preserves basket co-occurrence (for FP-Growth /
    Apriori) and repeat-customer item matrices (for collaborative filtering),
    while keeping realistic raw noise (cancelled invoices / invalid rows) so
    automated cleaning tests exercise real edge cases.
    """
    country_df = df_raw[df_raw["Country"] == country].copy()
    if len(country_df) <= target_rows:
        return country_df.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    invoice_sizes = country_df.groupby("InvoiceNo", sort=True).size()
    invoices = invoice_sizes.index.to_numpy()
    shuffled_idx = rng.permutation(len(invoices))

    chosen_invoices: list[str] = []
    total = 0
    for pos in shuffled_idx:
        inv = str(invoices[pos])
        chosen_invoices.append(inv)
        total += int(invoice_sizes.iloc[pos])
        if total >= target_rows:
            break

    sample = country_df[country_df["InvoiceNo"].isin(chosen_invoices)]
    return sample.reset_index(drop=True)


def make_kse100_sample(
    df_raw: pd.DataFrame,
    n_days: int = 300,
) -> pd.DataFrame:
    """Take the most recent ``n_days`` contiguous trading days in original raw format."""
    parsed_dates = pd.to_datetime(df_raw["Date"], format="mixed", errors="coerce")
    order = parsed_dates.sort_values(ascending=False).index
    recent = df_raw.loc[order[:n_days]].reset_index(drop=True)
    return recent


def generate_all_samples(
    bank_rows: int = 1000,
    retail_rows: int = 5000,
    kse_days: int = 300,
) -> dict[str, Path]:
    """Generate all three reproducible sample CSV files into ``data/sample/``."""
    settings = get_settings()
    settings.sample_data_dir.mkdir(parents=True, exist_ok=True)
    outputs: dict[str, Path] = {}

    # 1. Bank churn sample
    bank_raw = load_raw_bank_data(mode="raw")
    bank_sample = make_bank_sample(bank_raw, n_rows=bank_rows, seed=settings.random_seed)
    bank_out = settings.bank_churn_path(mode="sample")
    bank_sample.to_csv(bank_out, index=False, encoding="utf-8")
    outputs["bank"] = bank_out
    logger.info("Wrote %d bank sample rows to %s", len(bank_sample), bank_out)

    # 2. Online retail sample
    retail_raw = load_raw_retail_data(mode="raw")
    retail_sample = make_retail_sample(
        retail_raw,
        country=settings.retail_default_country,
        target_rows=retail_rows,
        seed=settings.random_seed,
    )
    retail_out = settings.online_retail_path(mode="sample")
    retail_sample.to_csv(retail_out, index=False, encoding="latin-1")
    outputs["retail"] = retail_out
    logger.info("Wrote %d retail sample rows to %s", len(retail_sample), retail_out)

    # 3. KSE-100 sample
    kse_raw = load_raw_kse100_data(mode="raw")
    kse_sample = make_kse100_sample(kse_raw, n_days=kse_days)
    kse_out = settings.kse100_path(mode="sample")
    kse_sample.to_csv(kse_out, index=False, encoding="utf-8")
    outputs["kse100"] = kse_out
    logger.info("Wrote %d KSE-100 sample rows to %s", len(kse_sample), kse_out)

    return outputs


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    paths = generate_all_samples()
    for name, out_path in paths.items():
        print(f"Generated {name}: {out_path}")
