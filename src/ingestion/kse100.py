"""Ingestion and cleaning for the KSE-100 daily market index dataset.

Data-quality note discovered during inspection of ``KSE100 200802023.csv``:
The raw CSV concatenates two historical exports with different column layouts:
- Recent segment (2022-02-24 to 2023-02-28, 252 rows): Investing.com layout
  where ``Change %`` ends with ``%`` -> ``[Price=Close, Open, High, Low, Vol.=NaN, Change %]``.
- Earlier segment (2008-02-22 to 2021-02-23, 3,221 rows): PSX layout where
  columns are shifted -> ``[Price=Open, Open=High, High=Low, Low=Close,
  Vol.=PointChange, Change %=Volume]``.

``clean_kse100_data`` detects and realigns the shifted rows automatically so
downstream time-series models receive accurate OHLCV values.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.config import get_settings

REQUIRED_KSE_RAW_COLUMNS: tuple[str, ...] = (
    "Date",
    "Price",
    "Open",
    "High",
    "Low",
    "Vol.",
    "Change %",
)


def _parse_numeric_string(value: Any) -> float:
    """Convert formatted numeric strings (commas, %, K/M/B suffixes) to float."""
    if pd.isna(value):
        return float("nan")
    text = str(value).strip().replace(",", "").replace("%", "")
    if text in ("", "-", "nan", "None"):
        return float("nan")

    multiplier = 1.0
    suffix = text[-1].upper()
    if suffix == "K":
        multiplier = 1e3
        text = text[:-1]
    elif suffix == "M":
        multiplier = 1e6
        text = text[:-1]
    elif suffix == "B":
        multiplier = 1e9
        text = text[:-1]

    try:
        return float(text) * multiplier
    except ValueError:
        return float("nan")


def _is_standard_investing_row(df_raw: pd.DataFrame) -> pd.Series:
    """Identify rows following the Investing.com header layout (``Change %`` ends with ``%``)."""
    return df_raw["Change %"].astype(str).str.contains("%", na=False)


def load_raw_kse100_data(
    path: Path | None = None,
    mode: str | None = None,
) -> pd.DataFrame:
    """Load the raw KSE-100 daily CSV and validate expected raw column names."""
    settings = get_settings()
    csv_path = path or settings.kse100_path(mode)
    if not csv_path.exists():
        raise FileNotFoundError(f"KSE-100 dataset not found at {csv_path}")

    df = pd.read_csv(csv_path, encoding="utf-8-sig")
    missing_cols = [col for col in REQUIRED_KSE_RAW_COLUMNS if col not in df.columns]
    if missing_cols:
        raise ValueError(f"KSE-100 CSV is missing required columns: {missing_cols}")
    return df


def clean_kse100_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, realign shifted historical rows, and sort KSE-100 daily prices.

    Cleaning steps:
    1. Split rows by raw schema format (Investing.com vs shifted PSX export) and
       map both onto canonical ``Open, High, Low, Close, Volume`` columns.
    2. Parse mixed-format ``Date`` strings (e.g. ``2/28/2023`` and ``22-Feb-08``).
    3. Parse comma/percent formatted strings into ``float64``.
    4. Sort chronologically ascending and deduplicate by ``Date``.
    5. Track missing ``Volume`` via ``VolumeMissing`` and fill missing values with ``0.0``.
    6. Compute canonical ``DailyReturn`` and ``ChangePct`` from ``Close``.
    """
    std_mask = _is_standard_investing_row(df)

    std_part = df.loc[std_mask].copy()
    std_norm = pd.DataFrame(
        {
            "Date": std_part["Date"],
            "Open": std_part["Open"],
            "High": std_part["High"],
            "Low": std_part["Low"],
            "Close": std_part["Price"],
            "Volume": std_part["Vol."],
        }
    )

    shifted_part = df.loc[~std_mask].copy()
    shifted_norm = pd.DataFrame(
        {
            "Date": shifted_part["Date"],
            "Open": shifted_part["Price"],
            "High": shifted_part["Open"],
            "Low": shifted_part["High"],
            "Close": shifted_part["Low"],
            "Volume": shifted_part["Change %"],
        }
    )

    cleaned = pd.concat([std_norm, shifted_norm], ignore_index=True)
    cleaned["Date"] = pd.to_datetime(cleaned["Date"], format="mixed", errors="coerce")

    for col in ("Open", "High", "Low", "Close", "Volume"):
        cleaned[col] = cleaned[col].map(_parse_numeric_string).astype(np.float64)

    cleaned = cleaned.dropna(subset=["Date", "Close", "Open", "High", "Low"])
    cleaned = cleaned.sort_values("Date", ascending=True)
    cleaned = cleaned.drop_duplicates(subset=["Date"], keep="last")

    cleaned["VolumeMissing"] = cleaned["Volume"].isna().astype(int)
    cleaned["Volume"] = cleaned["Volume"].fillna(0.0)
    cleaned["DailyReturn"] = cleaned["Close"].pct_change().fillna(0.0)
    cleaned["ChangePct"] = (cleaned["DailyReturn"] * 100.0).round(4)

    ordered_cols = [
        "Date",
        "Open",
        "High",
        "Low",
        "Close",
        "Volume",
        "VolumeMissing",
        "ChangePct",
        "DailyReturn",
    ]
    return cleaned[ordered_cols].reset_index(drop=True)


def load_clean_kse100_data(
    path: Path | None = None,
    mode: str | None = None,
) -> pd.DataFrame:
    """Convenience wrapper that loads and cleans the KSE-100 dataset."""
    raw = load_raw_kse100_data(path=path, mode=mode)
    return clean_kse100_data(raw)


def kse100_quality_report(df_raw: pd.DataFrame) -> dict[str, Any]:
    """Return a structured data-quality summary for raw KSE-100 data."""
    parsed_dates = pd.to_datetime(df_raw["Date"], format="mixed", errors="coerce")
    std_mask = _is_standard_investing_row(df_raw)
    cleaned = clean_kse100_data(df_raw)

    date_gaps = cleaned["Date"].diff().dt.days
    max_gap_days = int(date_gaps.max()) if len(cleaned) > 1 else 0

    return {
        "rows": int(len(df_raw)),
        "columns": int(df_raw.shape[1]),
        "unparseable_dates": int(parsed_dates.isna().sum()),
        "duplicate_dates": int(parsed_dates.duplicated().sum()),
        "standard_format_rows": int(std_mask.sum()),
        "shifted_schema_rows": int((~std_mask).sum()),
        "date_min": str(cleaned["Date"].min().date()) if len(cleaned) else None,
        "date_max": str(cleaned["Date"].max().date()) if len(cleaned) else None,
        "max_calendar_gap_days": max_gap_days,
        "missing_volume_rows": int(cleaned["VolumeMissing"].sum()),
        "post_clean_high_below_low": int((cleaned["High"] < cleaned["Low"]).sum()),
    }
