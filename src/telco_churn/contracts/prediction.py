"""Serving request/response schemas, risk bands, and batch validation helpers."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

RiskBand = Literal["LOW", "MEDIUM", "HIGH"]


def assign_risk_band(
    probability: float,
    low_max: float = 0.30,
    medium_max: float = 0.60,
) -> RiskBand:
    """Map churn probability [0, 1] into LOW / MEDIUM / HIGH action bands."""
    # Map continuous probability into actionable business tiers
    if probability < low_max:
        return "LOW"
    if probability < medium_max:
        return "MEDIUM"
    return "HIGH"


class TopDriver(BaseModel):
    model_config = ConfigDict(extra="forbid")

    feature: str
    impact: float


class PredictionResponse(BaseModel):
    model_config = ConfigDict(extra="forbid")

    churn_probability: float = Field(ge=0.0, le=1.0)
    predicted_churn: bool
    risk_band: RiskBand
    model_version: str
    threshold: float = Field(ge=0.0, le=1.0)
    top_drivers: list[TopDriver]
    request_id: str
    timestamp_utc: str


class HealthResponse(BaseModel):
    status: Literal["ok"]


class ReadyResponse(BaseModel):
    # Exposes both MLflow model lineage and container app code lineage
    status: Literal["ready"]
    model_version: str
    threshold: float
    app_version: str
    git_sha: str
