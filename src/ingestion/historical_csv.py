"""Loader and cleaner for the historical KSE-100 index CSV (2008–2023)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def _parse_numeric(series: pd.Series) -> pd.Series:
    """Convert string numbers with commas, K/M/B suffixes, or '%' into floats."""
    cleaned = (
        series.astype("string")
        .str.strip()
        .str.replace(",", "", regex=False)
        .str.replace("%", "", regex=False)
    )
    cleaned = cleaned.mask(cleaned.isin(["", "nan", "None", "-", "<NA>"]))
    if cleaned.isna().all():
        return pd.Series(np.nan, index=series.index, dtype="float64")
    multipliers = pd.Series(1.0, index=cleaned.index, dtype="float64")
    for suffix, mult in (("K", 1e3), ("M", 1e6), ("B", 1e9)):
        mask = cleaned.str.endswith(suffix, na=False).fillna(False).to_numpy(dtype=bool)
        if mask.any():
            multipliers.loc[mask] = mult
            cleaned.loc[mask] = cleaned.loc[mask].str[:-1]
    return pd.to_numeric(cleaned, errors="coerce").astype("float64") * multipliers


def _parse_mixed_dates(series: pd.Series) -> pd.Series:
    """Parse mixed date formats such as M/D/YYYY (2/28/2023) and DD-Mon-YY (28-Feb-08)."""
    s = series.astype(str).str.strip()
    parsed = pd.to_datetime(s, format="%m/%d/%Y", errors="coerce")
    missing = parsed.isna()
    if missing.any():
        parsed.loc[missing] = pd.to_datetime(s.loc[missing], format="%d-%b-%y", errors="coerce")
    still_missing = parsed.isna()
    if still_missing.any():
        parsed.loc[still_missing] = pd.to_datetime(s.loc[still_missing], errors="coerce")
    return parsed


def load_historical_kse100_csv(csv_path: Path) -> pd.DataFrame:
    """Load and normalize the historical KSE-100 CSV into canonical OHLCV format.

    The raw `KSE100 200802023.csv` file combines two schemas under one header:
      - Schema A (rows where `Change %` ends with '%', Feb 2022–Feb 2023):
        Date, Price (Close), Open, High, Low, Vol. (blank), Change %.
      - Schema B (older rows where `Change %` has no '%', Feb 2008–Feb 2021):
        columns are shifted by one position — Price=Open, Open=High, High=Low,
        Low=Close, Vol.=PointChange, Change %=Volume.

    Both schemas are detected automatically and mapped to:
        `['date', 'symbol', 'open', 'high', 'low', 'close', 'volume', 'source']`.
    """
    raw = pd.read_csv(csv_path)
    required = {"Date", "Price", "Open", "High", "Low", "Vol.", "Change %"}
    missing_cols = required - set(raw.columns)
    if missing_cols:
        raise ValueError(f"Historical KSE-100 CSV missing columns: {sorted(missing_cols)}")

    is_modern = raw["Change %"].astype(str).str.contains("%", na=False)

    modern = raw.loc[is_modern].copy()
    modern_df = pd.DataFrame(
        {
            "date": _parse_mixed_dates(modern["Date"]),
            "symbol": "KSE100",
            "open": _parse_numeric(modern["Open"]),
            "high": _parse_numeric(modern["High"]),
            "low": _parse_numeric(modern["Low"]),
            "close": _parse_numeric(modern["Price"]),
            "volume": _parse_numeric(modern["Vol."]).fillna(0.0),
            "source": "historical_csv",
        }
    )

    legacy = raw.loc[~is_modern].copy()
    legacy_df = pd.DataFrame(
        {
            "date": _parse_mixed_dates(legacy["Date"]),
            "symbol": "KSE100",
            "open": _parse_numeric(legacy["Price"]),
            "high": _parse_numeric(legacy["Open"]),
            "low": _parse_numeric(legacy["High"]),
            "close": _parse_numeric(legacy["Low"]),
            "volume": _parse_numeric(legacy["Change %"]).fillna(0.0),
            "source": "historical_csv_legacy",
        }
    )

    combined = pd.concat([legacy_df, modern_df], ignore_index=True)
    combined = combined.dropna(subset=["date", "close"])
    combined = combined.sort_values("date").drop_duplicates(subset=["date"], keep="last")
    return combined.reset_index(drop=True)
