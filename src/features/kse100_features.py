"""Strictly causal lag and rolling feature engineering for KSE-100 forecasting."""

from __future__ import annotations

import numpy as np
import pandas as pd

KSE_LAG_FEATURE_COLS: tuple[str, ...] = (
    "ret_lag_1",
    "ret_lag_2",
    "ret_lag_3",
    "ret_lag_5",
    "ret_lag_10",
    "ma_ratio_5",
    "ma_ratio_10",
    "ma_ratio_20",
    "rolling_std_5",
    "rolling_std_10",
    "rolling_std_20",
    "hl_range_pct",
    "oc_return",
    "day_of_week",
    "month",
)


def build_kse100_supervised_features(df: pd.DataFrame) -> pd.DataFrame:
    """Build lag/rolling features from historical prices to predict next-day return.

    Every feature at row ``t`` uses ONLY information available at or before day ``t``,
    while ``TargetReturn`` is day ``t+1``'s percentage return and ``TargetClose``
    is day ``t+1``'s closing price. Predicting returns instead of raw price levels
    prevents tree-based models from failing to extrapolate outside the training
    price range.
    """
    out = df.sort_values("Date", ascending=True).reset_index(drop=True).copy()
    close = out["Close"]
    ret = close.pct_change()

    out["ret_lag_1"] = ret
    out["ret_lag_2"] = ret.shift(1)
    out["ret_lag_3"] = ret.shift(2)
    out["ret_lag_5"] = ret.shift(4)
    out["ret_lag_10"] = ret.shift(9)

    for window in (5, 10, 20):
        ma = close.rolling(window=window).mean()
        out[f"ma_ratio_{window}"] = (close / ma) - 1.0
        out[f"rolling_std_{window}"] = ret.rolling(window=window).std()

    out["hl_range_pct"] = (out["High"] - out["Low"]) / close.replace(0, np.nan)
    out["oc_return"] = (out["Close"] - out["Open"]) / out["Open"].replace(0, np.nan)
    out["day_of_week"] = out["Date"].dt.dayofweek.astype(float)
    out["month"] = out["Date"].dt.month.astype(float)

    out["TargetClose"] = close.shift(-1)
    out["TargetReturn"] = (out["TargetClose"] - close) / close

    needed = list(KSE_LAG_FEATURE_COLS) + ["TargetClose", "TargetReturn"]
    return out.dropna(subset=needed).reset_index(drop=True)

