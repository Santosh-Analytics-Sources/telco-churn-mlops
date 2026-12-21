"""Canonical 9-feature contract shared by training, evaluation, FastAPI, and Streamlit."""

from __future__ import annotations

from typing import Literal, get_args

from pydantic import BaseModel, ConfigDict, Field

# Allowed domain values matching the IBM Telco dataset categories
ContractType = Literal["Month-to-month", "One year", "Two year"]
InternetServiceType = Literal["DSL", "Fiber optic", "No"]
OnlineSecurityType = Literal["Yes", "No", "No internet service"]
TechSupportType = Literal["Yes", "No", "No internet service"]
PaymentMethodType = Literal[
    "Electronic check",
    "Mailed check",
    "Bank transfer (automatic)",
    "Credit card (automatic)",
]
PaperlessBillingType = Literal["Yes", "No"]

# Single source of truth for feature order across train, eval, FastAPI, and UI
NUMERIC_FEATURES: tuple[str, ...] = ("tenure", "MonthlyCharges", "TotalCharges")
CATEGORICAL_FEATURES: tuple[str, ...] = (
    "Contract",
    "InternetService",
    "OnlineSecurity",
    "TechSupport",
    "PaymentMethod",
    "PaperlessBilling",
)
ALL_FEATURES: tuple[str, ...] = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Shared with Pandera schemas and Streamlit dropdowns to prevent category drift
ALLOWED_CATEGORIES: dict[str, tuple[str, ...]] = {
    "Contract": get_args(ContractType),
    "InternetService": get_args(InternetServiceType),
    "OnlineSecurity": get_args(OnlineSecurityType),
    "TechSupport": get_args(TechSupportType),
    "PaymentMethod": get_args(PaymentMethodType),
    "PaperlessBilling": get_args(PaperlessBillingType),
}


def derive_total_charges(tenure: int, monthly_charges: float) -> float:
    """Estimate TotalCharges when historical billing is unknown (UI approximation only).

    Note: In the IBM Telco dataset, TotalCharges is an independent historical billing figure
    that can differ from tenure * MonthlyCharges due to plan/price changes.
    """
    # New customers (tenure=0) have not been billed yet
    if tenure == 0:
        return 0.0
    return round(float(tenure) * float(monthly_charges), 2)


class CustomerFeatures(BaseModel):
    """Strict 9-feature input schema enforced across training, FastAPI, and Streamlit."""

    # Forbid unknown fields (e.g., PII/gender) and trim accidental whitespace
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    tenure: int = Field(ge=0, le=120, description="Months the customer has stayed.")
    MonthlyCharges: float = Field(ge=0.0, le=500.0, description="Current monthly charge (USD).")
    TotalCharges: float = Field(ge=0.0, le=50000.0, description="Cumulative amount charged (USD).")
    Contract: ContractType
    InternetService: InternetServiceType
    OnlineSecurity: OnlineSecurityType
    TechSupport: TechSupportType
    PaymentMethod: PaymentMethodType
    PaperlessBilling: PaperlessBillingType
