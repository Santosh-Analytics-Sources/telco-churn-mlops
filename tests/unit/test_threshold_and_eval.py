"""Unit tests for OOF threshold selection, evaluation metrics, slice audit, and promotion gate."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from configs.settings import PromotionConfig
from telco_churn.models.evaluate import (
    compute_business_impact,
    compute_classification_metrics,
    compute_slice_audit,
    save_calibration_curve_plot,
    save_threshold_curve_plot,
)
from telco_churn.models.register import evaluate_promotion_gate
from telco_churn.models.threshold import select_oof_threshold


def test_oof_threshold_respects_recall_and_precision_floors() -> None:
    # Feasible OOF curve should find a cutoff meeting both recall and precision constraints
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.92, 0.81, 0.68, 0.25, 0.55, 0.40, 0.30, 0.20, 0.10, 0.05])

    res = select_oof_threshold(
        y_true=y_true,
        y_prob=y_prob,
        target_recall=0.75,
        min_precision=0.70,
        fallback_threshold=0.50,
    )
    assert res.used_fallback is False
    assert res.oof_recall >= 0.75
    assert res.oof_precision >= 0.70


def test_oof_threshold_falls_back_when_precision_floor_unreachable() -> None:
    # Inverted probabilities make constraints impossible -> must return fallback_threshold
    y_true = np.array([1, 0, 0, 0, 0, 0, 0, 0, 0, 0])
    y_prob = np.array([0.10, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.05])

    res = select_oof_threshold(
        y_true=y_true,
        y_prob=y_prob,
        target_recall=0.90,
        min_precision=0.80,
        fallback_threshold=0.50,
    )
    assert res.used_fallback is True
    assert res.threshold == 0.50


def test_slice_audit_computes_recall_and_fpr_per_slice() -> None:
    df = pd.DataFrame(
        {
            "Contract": ["Month-to-month", "Month-to-month", "Two year", "Two year"],
            "SeniorCitizen": [1, 0, 1, 0],
        }
    )
    y_true = np.array([1, 0, 1, 0])
    y_prob = np.array([0.80, 0.60, 0.30, 0.10])

    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.50)
    audit = compute_slice_audit(df, y_true, y_prob, threshold=0.50)

    assert metrics["recall"] == 0.5
    assert audit["Contract"]["Month-to-month"]["recall"] == 1.0
    assert audit["Contract"]["Month-to-month"]["fpr"] == 1.0
    assert audit["SeniorCitizen"]["0"]["fpr"] == 0.5


def test_promotion_gate_blocks_weak_candidate_and_protects_champion() -> None:
    # Candidate must clear all 3 floors AND beat @champion by >= min_improvement (0.005)
    promo = PromotionConfig(
        min_pr_auc=0.63,
        min_recall=0.65,
        min_precision=0.45,
        min_improvement=0.005,
    )
    strong = {"pr_auc": 0.67, "recall": 0.72, "precision": 0.54}
    weak_delta = {"pr_auc": 0.672, "recall": 0.72, "precision": 0.54}
    low_recall = {"pr_auc": 0.70, "recall": 0.50, "precision": 0.60}

    assert evaluate_promotion_gate(strong, promo, current_champion_pr_auc=None)[0] is True
    assert evaluate_promotion_gate(weak_delta, promo, current_champion_pr_auc=0.67)[0] is False
    assert evaluate_promotion_gate(low_recall, promo, current_champion_pr_auc=None)[0] is False


def test_calibration_threshold_plots_and_business_impact(tmp_path: Path) -> None:
    y_true = np.array([1, 1, 1, 0, 0, 0, 1, 0, 1, 0])
    y_prob = np.array([0.88, 0.72, 0.61, 0.45, 0.25, 0.12, 0.80, 0.30, 0.55, 0.10])

    metrics = compute_classification_metrics(y_true, y_prob, threshold=0.50)
    assert 0.0 <= metrics["brier_score"] <= 1.0

    impact = compute_business_impact(y_true, y_prob, threshold=0.50)
    assert impact["customers_evaluated"] == 10
    assert impact["customers_targeted"] == 5

    cal_png = save_calibration_curve_plot(y_true, y_prob, tmp_path / "cal.png")
    thr_png = save_threshold_curve_plot(y_true, y_prob, 0.50, 0.65, 0.45, tmp_path / "thr.png")
    assert cal_png.exists() and thr_png.exists()
