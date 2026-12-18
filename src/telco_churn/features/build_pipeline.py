"""ColumnTransformer builder fitted strictly inside every CV fold (zero leakage)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from telco_churn.contracts.features import CATEGORICAL_FEATURES, NUMERIC_FEATURES


def build_preprocessor(
    numeric_cols: Sequence[str] = NUMERIC_FEATURES,
    categorical_cols: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create an unfitted ColumnTransformer for the canonical 9 Telco Churn features.

    Important: Always fit this transformer inside each CV fold (via sklearn Pipeline)
    so imputation statistics, scaler means/stds, and encoder categories never leak
    from validation or holdout folds.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_cols)),
            ("cat", categorical_pipeline, list(categorical_cols)),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )


def build_model_pipeline(
    estimator: Any,
    numeric_cols: Sequence[str] = NUMERIC_FEATURES,
    categorical_cols: Sequence[str] = CATEGORICAL_FEATURES,
) -> Pipeline:
    """Wrap a fresh unfitted preprocessor and estimator into a single sklearn Pipeline."""
    preprocessor = build_preprocessor(
        numeric_cols=numeric_cols,
        categorical_cols=categorical_cols,
    )
    return Pipeline(
        steps=[
            ("preprocessor", preprocessor),
            ("model", estimator),
        ]
    )


def get_feature_names(preprocessor: ColumnTransformer) -> list[str]:
    """Return human-readable output feature names from a fitted ColumnTransformer."""
    return [str(name) for name in preprocessor.get_feature_names_out()]
