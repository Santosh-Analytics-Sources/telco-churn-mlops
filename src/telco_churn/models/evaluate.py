"""Centralized classification metrics, slice fairness audit, and confusion matrix plotting."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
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

    roc_auc = float(roc_auc_score(y_arr, p_arr)) if len(np.unique(y_arr)) > 1 else 0.0
    return {
        "pr_auc": round(float(average_precision_score(y_arr, p_arr)), 4),
        "roc_auc": round(roc_auc, 4),
        "recall": round(float(recall_score(y_arr, y_pred, zero_division=0)), 4),
        "precision": round(float(precision_score(y_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_arr, y_pred, zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_arr, y_pred)), 4),
        "threshold": round(float(threshold), 4),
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
            tn, fp, fn, tp = confusion_matrix(y_s, p_s, labels=[0, 1]).ravel()
            fpr = float(fp / (fp + tn)) if (fp + tn) > 0 else 0.0
            col_report[str(value)] = {
                "count": int(mask.sum()),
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
