"""Out-of-fold (OOF) classification threshold selector with precision floor anti-gaming."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from numpy.typing import ArrayLike
from sklearn.metrics import f1_score, precision_recall_curve, precision_score, recall_score


@dataclass(frozen=True)
class ThresholdResult:
    """Selected operating threshold fitted strictly on out-of-fold validation probabilities."""

    threshold: float
    oof_recall: float
    oof_precision: float
    oof_f1: float
    used_fallback: bool

    def to_dict(self) -> dict[str, float | bool]:
        return asdict(self)


def select_oof_threshold(
    y_true: ArrayLike,
    y_prob: ArrayLike,
    target_recall: float,
    min_precision: float,
    fallback_threshold: float = 0.50,
) -> ThresholdResult:
    """Choose the highest-F1 threshold meeting both target_recall and min_precision on OOF data."""
    y_arr = np.asarray(y_true, dtype=int)
    p_arr = np.asarray(y_prob, dtype=float)

    precisions, recalls, thresholds = precision_recall_curve(y_arr, p_arr)
    if len(thresholds) == 0:
        return _eval_fallback(y_arr, p_arr, fallback_threshold)

    # precision_recall_curve returns N+1 precisions/recalls for N thresholds; drop trailing point
    prec = precisions[:-1]
    rec = recalls[:-1]
    # Dual constraint prevents gaming recall by predicting Churn=1 for every customer
    valid_mask = (rec >= target_recall) & (prec >= min_precision)

    # Fall back safely if no threshold satisfies both business constraints simultaneously
    if not np.any(valid_mask):
        return _eval_fallback(y_arr, p_arr, fallback_threshold)

    # Among all valid thresholds, pick the one maximizing F1 balance
    valid_idx = np.flatnonzero(valid_mask)
    denom = prec[valid_idx] + rec[valid_idx]
    f1s = np.where(denom > 0.0, 2.0 * prec[valid_idx] * rec[valid_idx] / denom, 0.0)
    best_pos = int(valid_idx[int(np.argmax(f1s))])

    return ThresholdResult(
        threshold=round(float(thresholds[best_pos]), 4),
        oof_recall=round(float(rec[best_pos]), 4),
        oof_precision=round(float(prec[best_pos]), 4),
        oof_f1=round(float(f1s[int(np.argmax(f1s))]), 4),
        used_fallback=False,
    )


def _eval_fallback(
    y_arr: np.ndarray,
    p_arr: np.ndarray,
    fallback_threshold: float,
) -> ThresholdResult:
    """Evaluate metrics at the configured fallback cutoff when constraints are infeasible."""
    preds = (p_arr >= fallback_threshold).astype(int)
    return ThresholdResult(
        threshold=round(float(fallback_threshold), 4),
        oof_recall=round(float(recall_score(y_arr, preds, zero_division=0)), 4),
        oof_precision=round(float(precision_score(y_arr, preds, zero_division=0)), 4),
        oof_f1=round(float(f1_score(y_arr, preds, zero_division=0)), 4),
        used_fallback=True,
    )
