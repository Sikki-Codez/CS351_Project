"""Pydantic v2 request and response schemas for the AlphaFlow FastAPI service."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ModelStatus(BaseModel):
    """Load state and active version for a single ML task."""

    loaded: bool
    version: str | None = None
    model_name: str | None = None
    error: str | None = None


class HealthResponse(BaseModel):
    """Service health check payload including loaded model versions."""

    status: Literal["ok", "degraded"]
    service: str
    data_mode: str
    loaded_models: int
    total_models: int
    models: dict[str, ModelStatus]


class ChurnRequest(BaseModel):
    """Single bank customer feature payload for churn prediction."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "CreditScore": 650,
                "Geography": "Germany",
                "Gender": "Female",
                "Age": 45,
                "Tenure": 4,
                "Balance": 120000.0,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 0,
                "EstimatedSalary": 90000.0,
                "Satisfaction Score": 3,
                "Card Type": "GOLD",
                "Point Earned": 600,
            }
        },
    )

    CreditScore: float = Field(..., ge=300, le=900)
    Geography: str = Field(..., min_length=1)
    Gender: str = Field(..., min_length=1)
    Age: float = Field(..., ge=18, le=120)
    Tenure: int = Field(..., ge=0, le=50)
    Balance: float = Field(..., ge=0.0)
    NumOfProducts: int = Field(..., ge=1, le=10)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0.0)
    Satisfaction_Score: int = Field(default=3, alias="Satisfaction Score", ge=1, le=5)
    Card_Type: str = Field(default="GOLD", alias="Card Type")
    Point_Earned: float = Field(default=600.0, alias="Point Earned", ge=0.0)

    def to_feature_dict(self) -> dict[str, Any]:
        """Serialize using canonical column names expected by feature pipelines."""
        return self.model_dump(by_alias=True)


class ChurnResponse(BaseModel):
    """Single customer churn prediction with model metadata."""

    churn_prediction: int
    churn_probability: float
    model_name: str
    model_version: str


class BatchChurnItem(BaseModel):
    """Per-row prediction in a batch churn CSV upload response."""

    row_index: int
    churn_prediction: int
    churn_probability: float


class BatchChurnResponse(BaseModel):
    """Batch churn CSV upload response."""

    count: int
    model_name: str
    model_version: str
    predictions: list[BatchChurnItem]


class BalanceRequest(BaseModel):
    """Numeric feature payload for predicting bank account Balance."""

    model_config = ConfigDict(
        populate_by_name=True,
        json_schema_extra={
            "example": {
                "CreditScore": 680,
                "Age": 42,
                "Tenure": 5,
                "NumOfProducts": 1,
                "HasCrCard": 1,
                "IsActiveMember": 1,
                "EstimatedSalary": 95000.0,
                "Geography": "Germany",
                "Gender": "Male",
            }
        },
    )

    CreditScore: float = Field(..., ge=300, le=900)
    Age: float = Field(..., ge=18, le=120)
    Tenure: int = Field(..., ge=0, le=50)
    NumOfProducts: int = Field(..., ge=1, le=10)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0.0)
    Geography: str = Field(default="France", min_length=1)
    Gender: str = Field(default="Female", min_length=1)
    Satisfaction_Score: int = Field(default=3, alias="Satisfaction Score", ge=1, le=5)
    Card_Type: str = Field(default="GOLD", alias="Card Type")
    Point_Earned: float = Field(default=600.0, alias="Point Earned", ge=0.0)

    def to_feature_dict(self) -> dict[str, Any]:
        """Serialize using canonical column names expected by balance pipeline."""
        return self.model_dump(by_alias=True)


class BalanceResponse(BaseModel):
    """Account balance regression prediction."""

    predicted_balance: float
    model_name: str
    model_version: str


class SegmentRequest(BaseModel):
    """Numeric bank customer attributes for KMeans segmentation."""

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "CreditScore": 650,
                "Age": 45,
                "Tenure": 4,
                "Balance": 120000.0,
                "NumOfProducts": 2,
                "HasCrCard": 1,
                "IsActiveMember": 0,
                "EstimatedSalary": 90000.0,
            }
        }
    )

    CreditScore: float = Field(..., ge=300, le=900)
    Age: float = Field(..., ge=18, le=120)
    Tenure: int = Field(..., ge=0, le=50)
    Balance: float = Field(..., ge=0.0)
    NumOfProducts: int = Field(..., ge=1, le=10)
    HasCrCard: int = Field(..., ge=0, le=1)
    IsActiveMember: int = Field(..., ge=0, le=1)
    EstimatedSalary: float = Field(..., ge=0.0)


class SegmentResponse(BaseModel):
    """Assigned bank customer cluster and summary profile."""

    cluster_id: int
    cluster_profile: dict[str, float]
    model_name: str
    model_version: str


class RecommendationItem(BaseModel):
    """Single recommended retail product."""

    stock_code: str
    description: str
    score: float


class RecommendationResponse(BaseModel):
    """Top-N product recommendations for a retail customer."""

    customer_id: str
    strategy: str
    model_name: str
    model_version: str
    recommendations: list[RecommendationItem]


class SimilarItem(BaseModel):
    """Single similar retail product by cosine similarity."""

    stock_code: str
    description: str
    similarity: float


class SimilarItemsResponse(BaseModel):
    """Top-N similar items for a retail stock code."""

    stock_code: str
    description: str
    model_name: str
    model_version: str
    similar_items: list[SimilarItem]


class AssociationRuleItem(BaseModel):
    """Single frequent basket association rule."""

    antecedents: list[str]
    consequents: list[str]
    support: float
    confidence: float
    lift: float


class AssociationRulesResponse(BaseModel):
    """Top market-basket association rules."""

    model_name: str
    model_version: str
    country: str
    count: int
    rules: list[AssociationRuleItem]


class ForecastStep(BaseModel):
    """Single trading-day KSE-100 forecast point."""

    step: int
    date: str
    predicted_close: float
    predicted_return_pct: float


class KseForecastResponse(BaseModel):
    """Multi-day KSE-100 index forecast."""

    model_name: str
    model_version: str
    last_observed_date: str
    last_observed_close: float
    horizon: int
    forecasts: list[ForecastStep]
