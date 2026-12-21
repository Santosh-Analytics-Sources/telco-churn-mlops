"""Tier 3 Delayed-Label Performance Monitoring: compares live Recall/PR-AUC vs holdout baseline."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

from configs.settings import ParamsConfig, load_params
from telco_churn.models.evaluate import compute_classification_metrics


def evaluate_delayed_performance(
    delayed_df: pd.DataFrame,
    reference_metrics: dict[str, float],
    threshold: float,
    params: ParamsConfig,
) -> dict[str, Any]:
    """Compute delayed-label Recall/Precision/F1/PR-AUC and flag drops > max_recall_drop."""
    # Guard against noisy Recall alerts when too few delayed labels have matured
    n_samples = len(delayed_df)
    min_samples = params.monitoring.min_samples_for_evaluation
    if n_samples < min_samples:
        return {
            "status": "insufficient_samples",
            "n_samples": n_samples,
            "min_samples_required": min_samples,
            "alert_triggered": False,
            "retrain_recommended": False,
        }

    current_metrics = compute_classification_metrics(
        y_true=delayed_df[params.data.target_col].astype(int),
        y_prob=delayed_df["predicted_probability"].astype(float),
        threshold=threshold,
    )
    # Positive recall_drop means live Recall degraded below the holdout baseline
    ref_recall = float(reference_metrics["recall"])
    cur_recall = float(current_metrics["recall"])
    recall_drop = round(ref_recall - cur_recall, 4)
    max_drop = params.monitoring.max_recall_drop
    alert = recall_drop > max_drop

    return {
        "status": "evaluated",
        "n_samples": n_samples,
        "threshold": threshold,
        "reference_metrics": {
            "pr_auc": reference_metrics["pr_auc"],
            "recall": ref_recall,
            "precision": reference_metrics["precision"],
            "f1": reference_metrics["f1"],
        },
        "current_metrics": current_metrics,
        "recall_drop": recall_drop,
        "max_recall_drop": max_drop,
        "alert_triggered": alert,
        "retrain_recommended": alert,
    }


def run_performance_check(
    params: ParamsConfig,
    monitoring_dir: Path = Path("reports/monitoring"),
    eval_dir: Path = Path("reports/evaluation"),
) -> dict[str, Any]:
    """Load delayed_labels.parquet + holdout metrics.json and write perf_report.json."""
    delayed_df = pd.read_parquet(monitoring_dir / "delayed_labels.parquet")
    metrics_json = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))

    report = evaluate_delayed_performance(
        delayed_df=delayed_df,
        reference_metrics=metrics_json["lightgbm"],
        threshold=float(metrics_json["selected_threshold"]),
        params=params,
    )
    out_path = monitoring_dir / "perf_report.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"[perf] n={report['n_samples']} | "
        f"ref_recall={report.get('reference_metrics', {}).get('recall')} -> "
        f"cur_recall={report.get('current_metrics', {}).get('recall')} | "
        f"drop={report.get('recall_drop')} (max={params.monitoring.max_recall_drop}) | "
        f"alert={report['alert_triggered']}"
    )
    return report


def main() -> None:
    run_performance_check(load_params())


if __name__ == "__main__":
    main()
