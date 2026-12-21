"""Fast integration smoke test verifying Dummy accuracy trap -> LogReg -> LightGBM pipeline."""

from __future__ import annotations

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression

from telco_churn.contracts.features import ALL_FEATURES
from telco_churn.features.build_pipeline import build_model_pipeline
from telco_churn.models.evaluate import compute_classification_metrics
from telco_churn.models.threshold import select_oof_threshold


def _synthetic_telco(n: int = 160, seed: int = 42) -> tuple[pd.DataFrame, np.ndarray]:
    # Generate a fast synthetic dataset whose churn signal mirrors Telco contract/tenure trends
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, size=n)
    monthly = rng.uniform(25.0, 110.0, size=n)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.55, 0.25, 0.20])
    internet = rng.choice(["DSL", "Fiber optic", "No"], size=n)
    logits = -1.6 + 1.8 * (contract == "Month-to-month") - 0.04 * tenure + 0.015 * monthly
    probs = 1.0 / (1.0 + np.exp(-logits))
    y = (rng.uniform(0.0, 1.0, size=n) < probs).astype(int)

    df = pd.DataFrame(
        {
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": np.round(tenure * monthly, 2),
            "Contract": contract,
            "InternetService": internet,
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], size=n),
            "TechSupport": rng.choice(["Yes", "No", "No internet service"], size=n),
            "PaymentMethod": rng.choice(
                ["Electronic check", "Mailed check", "Bank transfer (automatic)"], size=n
            ),
            "PaperlessBilling": rng.choice(["Yes", "No"], size=n),
        }
    )
    return df[list(ALL_FEATURES)], y


def test_dummy_trap_vs_logreg_vs_lightgbm_smoke() -> None:
    X, y = _synthetic_telco(160)
    X_tr, X_te = X.iloc[:120], X.iloc[120:]
    y_tr, y_te = y[:120], y[120:]

    dummy = build_model_pipeline(DummyClassifier(strategy="most_frequent")).fit(X_tr, y_tr)
    dummy_m = compute_classification_metrics(y_te, dummy.predict_proba(X_te)[:, 1], 0.50)

    logreg = build_model_pipeline(
        LogisticRegression(class_weight="balanced", max_iter=500, random_state=42)
    ).fit(X_tr, y_tr)
    logreg_m = compute_classification_metrics(y_te, logreg.predict_proba(X_te)[:, 1], 0.50)

    lgbm = build_model_pipeline(
        LGBMClassifier(n_estimators=25, num_leaves=15, random_state=42, verbose=-1)
    ).fit(X_tr, y_tr)
    lgbm_probs = lgbm.predict_proba(X_te)[:, 1]
    thr = select_oof_threshold(y_te, lgbm_probs, target_recall=0.65, min_precision=0.35)
    lgbm_m = compute_classification_metrics(y_te, lgbm_probs, thr.threshold)

    # Verify Dummy has 0% churn recall while both LogReg and LightGBM beat Dummy on PR-AUC
    assert dummy_m["recall"] == 0.0
    assert logreg_m["pr_auc"] > dummy_m["pr_auc"]
    assert lgbm_m["pr_auc"] > dummy_m["pr_auc"]
