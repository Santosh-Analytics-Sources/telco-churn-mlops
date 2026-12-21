"""Unit tests for split Pandera validation (strict trap vs pipeline), cleaning, and 80/20 split."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
import pytest
from pandera.errors import SchemaError, SchemaErrors

from configs.settings import load_params
from telco_churn.data.clean import clean_dataframe
from telco_churn.data.split import split_dataframe
from telco_churn.data.validate import validate_clean_df, validate_raw_df


def _sample_raw_df() -> pd.DataFrame:
    """Mini IBM-like dataset including a tenure == 0 row with blank TotalCharges."""
    rows = []
    for idx in range(20):
        is_new = idx == 0
        rows.append(
            {
                "customerID": f"CUST-{idx:04d}",
                "SeniorCitizen": idx % 2,
                "tenure": 0 if is_new else (idx * 3),
                "MonthlyCharges": 70.0 + idx,
                "TotalCharges": " " if is_new else f"{(idx * 3) * (70.0 + idx):.2f}",
                "Contract": "Month-to-month" if idx % 2 == 0 else "Two year",
                "InternetService": "Fiber optic" if idx % 2 == 0 else "DSL",
                "OnlineSecurity": "No",
                "TechSupport": "No",
                "PaymentMethod": "Electronic check",
                "PaperlessBilling": "Yes",
                "Churn": "Yes" if idx % 4 == 0 else "No",
            }
        )
    return pd.DataFrame(rows)


def test_strict_validation_catches_blank_total_charges_trap() -> None:
    # Strict mode must reject the whitespace TotalCharges row visibly
    df = _sample_raw_df()
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_raw_df(df, mode="strict")


def test_pipeline_validation_allows_blank_only_when_tenure_zero() -> None:
    df = _sample_raw_df()
    validated = validate_raw_df(df, mode="pipeline")
    assert len(validated) == len(df)


def test_pipeline_validation_rejects_blank_when_tenure_positive() -> None:
    # Blank TotalCharges is illegal once a customer has tenure > 0
    df = _sample_raw_df()
    df.loc[1, "TotalCharges"] = " "
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_raw_df(df, mode="pipeline")


def test_pipeline_validation_rejects_duplicate_customer_id() -> None:
    df = _sample_raw_df()
    df.loc[1, "customerID"] = df.loc[0, "customerID"]
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_raw_df(df, mode="pipeline")


def test_clean_coerces_zero_tenure_and_passes_strict_post_clean_gate() -> None:
    # Cleaning must drop customerID, coerce blank tenure==0 to 0.0, and map Churn to 0/1
    params = load_params(Path("params.yaml"))
    cleaned = clean_dataframe(_sample_raw_df(), params)

    assert "customerID" not in cleaned.columns
    assert cleaned.loc[0, "TotalCharges"] == 0.0
    assert int(cleaned.isna().sum().sum()) == 0
    assert set(cleaned["Churn"].unique()).issubset({0, 1})
    validate_clean_df(cleaned)


def test_stratified_split_preserves_ratio_without_leakage() -> None:
    params = load_params(Path("params.yaml"))
    cleaned = clean_dataframe(_sample_raw_df(), params)
    train_df, test_df = split_dataframe(cleaned, target_col="Churn", test_size=0.20, seed=42)

    assert len(train_df) == 16
    assert len(test_df) == 4
    assert pytest.approx(train_df["Churn"].mean(), abs=0.05) == test_df["Churn"].mean()
