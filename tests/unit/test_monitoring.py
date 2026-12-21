"""Unit tests for 3-tier Evidently drift (drift_share=0.30) and delayed-label monitoring."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from configs.settings import load_params
from telco_churn.monitoring.drift import evaluate_drift
from telco_churn.monitoring.performance import evaluate_delayed_performance
from telco_churn.monitoring.simulate_drift import simulate_production_batch
from telco_churn.monitoring.trigger_retrain import evaluate_monitoring_verdict


def _synthetic_reference(n: int = 400, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    tenure = rng.integers(1, 72, size=n)
    monthly = np.round(rng.uniform(35.0, 95.0, size=n), 2)
    contract = rng.choice(["Month-to-month", "One year", "Two year"], size=n, p=[0.45, 0.25, 0.30])
    payment = rng.choice(
        [
            "Electronic check",
            "Mailed check",
            "Bank transfer (automatic)",
            "Credit card (automatic)",
        ],
        size=n,
    )
    prob = np.clip(0.15 + 0.55 * (contract == "Month-to-month") - 0.004 * tenure, 0.02, 0.98)
    churn = (rng.uniform(0.0, 1.0, size=n) < prob).astype(int)
    return pd.DataFrame(
        {
            "tenure": tenure,
            "MonthlyCharges": monthly,
            "TotalCharges": np.round(tenure * monthly, 2),
            "Contract": contract,
            "InternetService": rng.choice(["DSL", "Fiber optic", "No"], size=n),
            "OnlineSecurity": rng.choice(["Yes", "No", "No internet service"], size=n),
            "TechSupport": rng.choice(["Yes", "No", "No internet service"], size=n),
            "PaymentMethod": payment,
            "PaperlessBilling": rng.choice(["Yes", "No"], size=n),
            "predicted_probability": np.round(prob, 4),
            "predicted_churn": (prob >= 0.50).astype(int),
            "Churn": churn,
        }
    )


def test_clean_simulation_does_not_trigger_data_drift() -> None:
    # In-distribution clean traffic must stay below the explicit drift_share=0.30 gate
    params = load_params(Path("params.yaml"))
    ref_df = _synthetic_reference(400)
    cur_df, _ = simulate_production_batch(ref_df, mode="clean", n_samples=350, seed=42)

    verdict = evaluate_drift(ref_df, cur_df, params)
    assert verdict["tier_1_data_drift"]["drift_share_threshold"] == 0.30
    assert verdict["tier_1_data_drift"]["total_features"] == 9
    assert verdict["tier_1_data_drift"]["drift_detected"] is False


def test_four_feature_drift_clears_030_threshold_and_flags_retrain() -> None:
    # 4/9 shifted features (~44.4% >= 30%) must trigger Tier 1, Tier 2, and Tier 3 alerts
    params = load_params(Path("params.yaml"))
    ref_df = _synthetic_reference(400)
    cur_df, delayed_df = simulate_production_batch(ref_df, mode="drift", n_samples=350, seed=42)

    verdict = evaluate_drift(ref_df, cur_df, params)
    t1 = verdict["tier_1_data_drift"]
    assert t1["drift_detected"] is True
    assert t1["drifted_feature_share"] >= 0.30
    assert verdict["tier_2_prediction_drift"]["drift_detected"] is True
    assert verdict["retrain_recommended"] is True

    # Tier 3: Delayed-label Recall drop > max_recall_drop (0.08) triggers alert
    ref_metrics = {"pr_auc": 0.66, "recall": 0.78, "precision": 0.55, "f1": 0.64}
    perf = evaluate_delayed_performance(delayed_df, ref_metrics, threshold=0.50, params=params)
    assert perf["status"] == "evaluated"
    assert perf["recall_drop"] > params.monitoring.max_recall_drop
    assert perf["alert_triggered"] is True


def test_delayed_performance_skips_below_min_samples() -> None:
    params = load_params(Path("params.yaml"))
    small_df = pd.DataFrame({"predicted_probability": [0.7, 0.2], "Churn": [1, 0]})
    ref_metrics = {"pr_auc": 0.66, "recall": 0.75, "precision": 0.54, "f1": 0.63}

    perf = evaluate_delayed_performance(small_df, ref_metrics, threshold=0.50, params=params)
    assert perf["status"] == "insufficient_samples"
    assert perf["alert_triggered"] is False


def test_covariate_mode_shifts_inputs_without_flipping_labels() -> None:
    # Covariate mode tests pure input drift while preserving ground-truth Churn labels
    params = load_params(Path("params.yaml"))
    ref_df = _synthetic_reference(400)
    clean_cur, clean_delayed = simulate_production_batch(ref_df, mode="clean", n_samples=350)
    cov_cur, cov_delayed = simulate_production_batch(ref_df, mode="covariate", n_samples=350)

    assert (clean_delayed["Churn"].to_numpy() == cov_delayed["Churn"].to_numpy()).all()
    verdict = evaluate_drift(ref_df, cov_cur, params)
    assert verdict["tier_1_data_drift"]["drift_detected"] is True
    assert len(clean_cur) == len(cov_cur)


def test_monitoring_verdict_combines_drift_and_recall_alerts() -> None:
    clean = evaluate_monitoring_verdict(
        {
            "tier_1_data_drift": {"drift_detected": False},
            "tier_2_prediction_drift": {"drift_detected": False},
        },
        {"alert_triggered": False},
    )
    assert clean["should_retrain"] is False

    drifted = evaluate_monitoring_verdict(
        {
            "tier_1_data_drift": {
                "drift_detected": True,
                "drifted_feature_count": 4,
                "total_features": 9,
                "drifted_feature_share": 0.4444,
            },
            "tier_2_prediction_drift": {"drift_detected": True},
        },
        {"alert_triggered": True, "recall_drop": 0.28, "max_recall_drop": 0.08},
    )
    assert drifted["should_retrain"] is True
    assert len(drifted["reasons"]) == 3
