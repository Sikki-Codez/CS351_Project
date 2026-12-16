"""Pydantic request and response schemas for AlphaFlow FastAPI endpoints."""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, Field

DISCLAIMER = (
    "AlphaFlow is an academic decision-support project and NOT financial advice. "
    "No profit is guaranteed; PSX markets exhibit near-random-walk behavior."
)

MODEL_SKILL_NOTE = (
    "Walk-forward weekly Spearman IC is ~0 (t-stat ~ -0.01), indicating no statistically "
    "significant cross-sectional ranking skill, and net of transaction costs the backtest "
    "does not beat KSE-100 buy-and-hold. This signal is informational only, not advice."
)


class StockFeaturePayload(BaseModel):
    """Numeric causal feature vector for direct return or direction inference."""

    ret_1d: float = 0.0
    ret_2d: float = 0.0
    ret_3d: float = 0.0
    ret_5d: float = 0.0
    ret_10d: float = 0.0
    ret_20d: float = 0.0
    close_to_sma5: float = 0.0
    close_to_sma20: float = 0.0
    close_to_sma50: float = 0.0
    sma5_to_sma20: float = 0.0
    vol_5d: float = 0.25
    vol_20d: float = 0.25
    vol_ratio_5_20: float = 1.0
    rsi_14: float = 50.0
    hl_range_pct: float = 0.02
    oc_return: float = 0.0
    log_volume: float = 12.0
    vol_zscore_20d: float = 0.0
    mkt_ret_1d: float = 0.0
    mkt_ret_5d: float = 0.0
    mkt_ret_20d: float = 0.0
    mkt_vol_20d: float = 0.18
    rel_ret_5d: float = 0.0
    day_of_week: float = 2.0
    month: float = 6.0
    sector_code: float = 0.0


class DirectionRequest(BaseModel):
    """Predict next-5-day direction using a PSX ticker symbol or explicit numeric features."""

    symbol: str | None = Field(default=None, description="PSX ticker symbol (e.g. OGDC)")
    features: StockFeaturePayload | None = Field(
        default=None, description="Optional explicit numeric feature payload"
    )


class RecommendRequest(BaseModel):
    """Content-based portfolio recommendation request."""

    risk_profile: str = Field(
        default="moderate",
        pattern="^(conservative|moderate|aggressive)$",
        description="Investor risk tolerance tier",
    )
    holdings: list[str] = Field(
        default_factory=list, description="Existing PSX tickers to diversify away from"
    )
    top_n: int = Field(default=5, ge=1, le=20)


class InvestPlanRequest(BaseModel):
    """ML-driven investment plan request (risk level + PKR budget)."""

    risk_level: str = Field(
        default="moderate",
        pattern="^(conservative|moderate|aggressive)$",
        description="Investor risk comfort: conservative, moderate, or aggressive",
    )
    budget_pkr: float = Field(default=100_000.0, ge=1_000.0, description="Investment budget in PKR")
    top_n: int = Field(default=5, ge=1, le=10)


class HealthResponse(BaseModel):
    status: str
    data_mode: str
    loaded_models: dict[str, str]
    missing_models: list[str]
    last_data_refresh_utc: str | None
    disclaimer: str = DISCLAIMER


class GenericAPIResponse(BaseModel):
    data: Any
    model_version: str | None = None
    disclaimer: str = DISCLAIMER
