"""Centralized classification metrics, slice fairness audit, and confusion matrix plotting."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

# No matplotlib.use("Agg") here: this module only saves PNGs, and forcing a backend on
# import would stop charts from showing inside notebooks (train.py sets Agg for scripts/CI)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.calibration import CalibrationDisplay
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
) -> dict[str, float]:
    """Compute core imbalanced-classification metrics at an explicit probability threshold."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    y_pred = (p_arr >= threshold).astype(int)

    # Guard ROC-AUC on single-class edge slices where roc_auc_score raises ValueError
    roc_auc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else 0.0
    return {
        "pr_auc": round(float(average_precision_score(y_arr, p_arr)), 4),
        "roc_auc": round(roc_auc, 4),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        # Brier score measures probability calibration quality (lower is better)
        "brier_score": round(float(brier_score_loss(y_arr, p_arr)), 4),
        "threshold": round(float(threshold), 4),
    }


def compute_business_impact(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
    *,
    campaign_cost: float = 300.0,
    churn_value: float = 5000.0,
    save_rate: float = 0.20,
) -> dict[str, float | int]:
    """Illustrative retention-campaign economics (not actual IBM dataset financial figures)."""
    y_arr = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    # Only predicted positives incur campaign cost; only captured true churners can be saved
    targeted = int(y_pred.sum())
    true_positives = int(((y_arr == 1) & (y_pred == 1)).sum())
    expected_saved = true_positives * save_rate
    campaign_spend = targeted * campaign_cost
    expected_retained_value = expected_saved * churn_value
    net_benefit = expected_retained_value - campaign_spend
    return {
        "customers_evaluated": len(y_arr),
        "customers_targeted": targeted,
        "true_churners_captured": true_positives,
        "expected_customers_retained": round(expected_saved, 1),
        "campaign_spend_inr": round(campaign_spend, 2),
        "expected_retained_value_inr": round(expected_retained_value, 2),
        "expected_net_benefit_inr": round(net_benefit, 2),
    }


def compute_slice_audit(
    df: pd.DataFrame,
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
    slice_cols: Sequence[str] = ("Contract", "SeniorCitizen"),
) -> dict[str, dict[str, dict[str, Any]]]:
    """Audit Recall, Precision, and False Positive Rate across key business/fairness slices."""
    y_arr = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)
    audit: dict[str, dict[str, dict[str, Any]]] = {}

    for col in slice_cols:
        if col not in df.columns:
            continue
        col_report: dict[str, dict[str, Any]] = {}
        for value in sorted(df[col].dropna().unique(), key=str):
            mask = (df[col] == value).to_numpy()
            y_s = y_arr[mask]
            p_s = y_pred[mask]
            # Force labels=[0, 1] so slices with 0 positives still unpack all 4 confusion counts
            tn, fp, fn, tp = confusion_matrix(y_s, p_s, labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            col_report[str(value)] = {
                "count": int(mask.sum()),
                "positives": int(y_s.sum()),
                "positive_rate": round(float(y_s.mean()), 4),
                "recall": round(float(recall_score(y_s, p_s, zero_division=0)), 4),
                "precision": round(float(precision_score(y_s, p_s, zero_division=0)), 4),
                "fpr": round(fpr, 4),
            }
        audit[col] = col_report
    return audit


def save_confusion_matrix_plot(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    threshold: float,
    out_path: Path,
) -> Path:
    """Save a crisp confusion matrix PNG for MLflow and CML PR reports."""
    y_arr = np.asarray(y_true, dtype=int)
    y_pred = (np.asarray(y_prob, dtype=float) >= threshold).astype(int)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    ConfusionMatrixDisplay.from_predictions(
        y_arr,
        y_pred,
        display_labels=["Stay (0)", "Churn (1)"],
        cmap="Blues",
        ax=ax,
    )
    ax.set_title(f"Holdout Confusion Matrix (threshold={threshold:.2f})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def save_calibration_curve_plot(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    out_path: Path,
) -> Path:
    """Save reliability/calibration curve PNG to inspect probability calibration."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    brier = float(brier_score_loss(y_arr, p_arr))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(5.5, 4.5))
    CalibrationDisplay.from_predictions(y_arr, p_arr, n_bins=10, name="LightGBM (raw)", ax=ax)
    ax.set_title(f"Probability Calibration Curve (Brier={brier:.4f})")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path


def save_threshold_curve_plot(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    selected_threshold: float,
    target_recall: float,
    min_precision: float,
    out_path: Path,
) -> Path:
    """Save Precision/Recall/F1 vs. threshold plot highlighting constraints and winning cutoff."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)
    # Diagnostic plot only: threshold was already chosen on OOF folds (never retune here)
    prec, rec, thr = precision_recall_curve(y_arr, p_arr)
    prec, rec = prec[:-1], rec[:-1]
    denom = prec + rec
    f1 = np.where(denom > 0.0, 2.0 * prec * rec / denom, 0.0)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.plot(thr, prec, label="Precision", color="#1f77b4")
    ax.plot(thr, rec, label="Recall", color="#ff7f0e")
    ax.plot(thr, f1, label="F1", color="#2ca02c", linestyle="--")
    ax.axhline(target_recall, color="#ff7f0e", linestyle=":", alpha=0.7, label="Target Recall")
    ax.axhline(min_precision, color="#1f77b4", linestyle=":", alpha=0.7, label="Min Precision")
    ax.axvline(
        selected_threshold,
        color="#d62728",
        linewidth=2,
        label=f"Selected ({selected_threshold:.2f})",
    )
    ax.set_xlabel("Decision Threshold")
    ax.set_ylabel("Score")
    ax.set_title(
        f"Holdout Diagnostic: Precision / Recall / F1 (OOF Threshold={selected_threshold:.2f})"
    )
    ax.legend(loc="best", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)
    return out_path
