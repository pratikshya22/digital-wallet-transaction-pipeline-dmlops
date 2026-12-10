"""
schemas.py — Pydantic Models for FastAPI
=========================================
Request and response schemas for the serving API. Pydantic validates the
JSON request body against the feature schema before inference.
"""

from typing import Dict, List, Optional

from pydantic import BaseModel, Field


class TransactionInput(BaseModel):
    """Input schema for a single transaction prediction request."""

    product_amount: float = Field(..., gt=0, description="Transaction amount in currency units")
    transaction_fee: float = Field(..., ge=0, description="Fee charged for the transaction")
    cashback: float = Field(..., ge=0, description="Cashback earned on the transaction")
    loyalty_points: int = Field(..., ge=0, description="Loyalty points earned")
    payment_method: str = Field(..., description="Payment method (e.g. UPI, Debit Card)")
    device_type: str = Field(..., description="Device used (e.g. Android, iOS, Web)")
    product_category: str = Field(..., description="Category of the product/service")
    location: str = Field(..., description="Transaction location type (e.g. Urban, Rural)")
    day_of_week: int = Field(..., ge=0, le=6, description="Day of week (0=Mon, 6=Sun)")
    month: int = Field(..., ge=1, le=12, description="Month (1-12)")
    quarter: int = Field(..., ge=1, le=4, description="Quarter (1-4)")

    model_config = {
        "json_schema_extra": {
            "example": {
                "product_amount": 1525.39,
                "transaction_fee": 36.69,
                "cashback": 19.19,
                "loyalty_points": 186,
                "payment_method": "Debit Card",
                "device_type": "iOS",
                "product_category": "Rent Payment",
                "location": "Urban",
                "day_of_week": 5,
                "month": 8,
                "quarter": 3,
            }
        }
    }


class PredictionResponse(BaseModel):
    """Response schema for a single prediction."""

    predicted_status: str = Field(..., description="Predicted transaction status")
    confidence: Optional[float] = Field(None, description="Max class probability")
    class_probabilities: Optional[Dict[str, float]] = Field(
        None, description="Probability per class"
    )
    model_name: str = Field(..., description="Name of the model used")


class BatchPredictionResponse(BaseModel):
    """Response schema for a batch of predictions."""

    model_name: str
    count: int
    predictions: List[PredictionResponse]


class HealthResponse(BaseModel):
    """Response schema for the /health endpoint."""

    status: str
    model_loaded: bool
    model_name: Optional[str] = None


class ModelInfoResponse(BaseModel):
    """Response schema for the /model/info endpoint."""

    model_name: str
    model_source: str
    registry_version: Optional[str] = None
    classes: List[str]
