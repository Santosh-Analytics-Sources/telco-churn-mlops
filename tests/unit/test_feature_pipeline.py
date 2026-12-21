"""Unit and contract tests for the ColumnTransformer feature pipeline."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from configs.settings import load_params
from telco_churn.contracts.features import ALL_FEATURES
from telco_churn.features.build_pipeline import (
    build_model_pipeline,
    build_preprocessor,
    get_feature_names,
)


def _sample_feature_df() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tenure": 1,
                "MonthlyCharges": 85.0,
                "TotalCharges": 85.0,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "TechSupport": "No",
                "PaymentMethod": "Electronic check",
                "PaperlessBilling": "Yes",
                "SeniorCitizen": 0,
            },
            {
                "tenure": 48,
                "MonthlyCharges": 55.0,
                "TotalCharges": 2640.0,
                "Contract": "Two year",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "TechSupport": "Yes",
                "PaymentMethod": "Credit card (automatic)",
                "PaperlessBilling": "No",
                "SeniorCitizen": 1,
            },
            {
                "tenure": 12,
                "MonthlyCharges": 70.0,
                "TotalCharges": 840.0,
                "Contract": "One year",
                "InternetService": "No",
                "OnlineSecurity": "No internet service",
                "TechSupport": "No internet service",
                "PaymentMethod": "Mailed check",
                "PaperlessBilling": "No",
                "SeniorCitizen": 0,
            },
        ]
    )


def test_preprocessor_uses_only_canonical_9_features_and_drops_audit_cols() -> None:
    # remainder='drop' must exclude audit-only SeniorCitizen from the encoded matrix
    params = load_params(Path("params.yaml"))
    df = _sample_feature_df()
    preprocessor = build_preprocessor(
        numeric_cols=params.features.numeric_cols,
        categorical_cols=params.features.categorical_cols,
    )

    transformed = preprocessor.fit_transform(df)
    names = get_feature_names(preprocessor)

    assert transformed.shape[0] == len(df)
    assert transformed.shape[1] == len(names)
    assert not any("SeniorCitizen" in name for name in names)
    assert set(params.features.numeric_cols).issubset(set(names))


def test_preprocessor_handles_unseen_categories_and_missing_values() -> None:
    # Serving-time unseen categories and NaNs must degrade cleanly to finite arrays
    train_df = _sample_feature_df()
    preprocessor = build_preprocessor()
    preprocessor.fit(train_df[list(ALL_FEATURES)])

    unseen_df = train_df[list(ALL_FEATURES)].iloc[[0]].copy()
    unseen_df.loc[0, "Contract"] = "Five year"
    unseen_df.loc[0, "MonthlyCharges"] = np.nan

    transformed = preprocessor.transform(unseen_df)
    assert np.isfinite(transformed).all()


def test_model_pipeline_fits_and_predicts_probabilities() -> None:
    df = _sample_feature_df()
    y = np.array([1, 0, 0])

    pipe = build_model_pipeline(LogisticRegression(class_weight="balanced", random_state=42))
    pipe.fit(df[list(ALL_FEATURES)], y)
    probs = pipe.predict_proba(df[list(ALL_FEATURES)])[:, 1]

    assert probs.shape == (len(df),)
    assert np.all((probs >= 0.0) & (probs <= 1.0))
