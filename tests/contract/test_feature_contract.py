"""Contract tests ensuring 9-feature train-serve parity between contracts and params.yaml."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from configs.settings import load_params
from telco_churn.contracts.features import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    NUMERIC_FEATURES,
    CustomerFeatures,
    derive_total_charges,
)


def test_feature_contract_matches_params_yaml_exactly() -> None:
    # Prevent train-serve drift by enforcing exact order & count match with params.yaml
    params = load_params(Path("params.yaml"))

    assert len(ALL_FEATURES) == 9
    assert tuple(params.features.numeric_cols) == NUMERIC_FEATURES
    assert tuple(params.features.categorical_cols) == CATEGORICAL_FEATURES
    assert tuple(params.features.all_cols) == ALL_FEATURES


def test_customer_features_accepts_valid_9_field_payload() -> None:
    payload = CustomerFeatures(
        tenure=12,
        MonthlyCharges=75.50,
        TotalCharges=derive_total_charges(12, 75.50),
        Contract="Month-to-month",
        InternetService="Fiber optic",
        OnlineSecurity="No",
        TechSupport="No",
        PaymentMethod="Electronic check",
        PaperlessBilling="Yes",
    )
    assert payload.TotalCharges == 906.0


def test_customer_features_rejects_unknown_fields_and_bad_categories() -> None:
    base = {
        "tenure": 6,
        "MonthlyCharges": 55.0,
        "TotalCharges": 330.0,
        "Contract": "Month-to-month",
        "InternetService": "DSL",
        "OnlineSecurity": "Yes",
        "TechSupport": "No",
        "PaymentMethod": "Mailed check",
        "PaperlessBilling": "No",
    }
    # Reject excluded demographics (extra='forbid') and invalid category labels
    with pytest.raises(ValidationError):
        CustomerFeatures.model_validate({**base, "gender": "Female"})

    with pytest.raises(ValidationError):
        CustomerFeatures.model_validate({**base, "Contract": "Weekly"})


def test_derive_total_charges_handles_zero_tenure() -> None:
    assert derive_total_charges(0, 89.95) == 0.0
    assert derive_total_charges(10, 70.35) == 703.5
