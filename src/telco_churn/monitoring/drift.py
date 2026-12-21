"""Tier 1 (9-feature Data Drift with explicit drift_share=0.30) & Tier 2 (Prediction Drift)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from evidently.metric_preset import DataDriftPreset
from evidently.report import Report

from configs.settings import ParamsConfig, load_params
from telco_churn.contracts.features import ALL_FEATURES


def evaluate_drift(
    reference_df: pd.DataFrame,
    current_df: pd.DataFrame,
    params: ParamsConfig,
    html_out: Path | None = None,
) -> dict[str, Any]:
    """Run Tier 1 (input data drift) and Tier 2 (prediction drift) separately via Evidently AI."""
    drift_share = params.monitoring.drift_share_threshold
    feature_cols = list(ALL_FEATURES)

    # Tier 1: Input Data Drift on the exact 9 features with explicit drift_share=0.30
    data_report = Report(metrics=[DataDriftPreset(drift_share=drift_share)])
    data_report.run(
        reference_data=reference_df[feature_cols],
        current_data=current_df[feature_cols],
    )
    if html_out is not None:
        html_out.parent.mkdir(parents=True, exist_ok=True)
        data_report.save_html(str(html_out))

    # Extract dataset-level verdict and per-feature drift flags from Evidently's JSON payload
    data_dict = data_report.as_dict()
    summary_res = data_dict["metrics"][0]["result"]
    table_res = data_dict["metrics"][1]["result"]["drift_by_columns"]
    drifted_features = sorted(
        col for col, details in table_res.items() if bool(details.get("drift_detected"))
    )

    data_drift_detected = bool(summary_res["dataset_drift"])
    drifted_count = int(summary_res["number_of_drifted_columns"])
    drifted_share = round(float(summary_res["share_of_drifted_columns"]), 4)

    # Tier 2: Prediction Drift strictly on predicted_probability (never diluted with 9 inputs)
    pred_drift_detected = False
    pred_drift_score: float | None = None
    if params.monitoring.prediction_drift_enabled:
        # Single-column preset avoids diluting prediction drift across 9 input features
        pred_report = Report(metrics=[DataDriftPreset(columns=["predicted_probability"])])
        pred_report.run(
            reference_data=reference_df[["predicted_probability"]],
            current_data=current_df[["predicted_probability"]],
        )
        pred_dict = pred_report.as_dict()
        pred_col_res = pred_dict["metrics"][1]["result"]["drift_by_columns"][
            "predicted_probability"
        ]
        pred_drift_detected = bool(pred_col_res["drift_detected"])
        pred_drift_score = round(float(pred_col_res["drift_score"]), 6)

    return {
        "tier_1_data_drift": {
            "drift_detected": data_drift_detected,
            "drifted_feature_count": drifted_count,
            "total_features": len(feature_cols),
            "drifted_feature_share": drifted_share,
            "drift_share_threshold": drift_share,
            "drifted_features": drifted_features,
        },
        "tier_2_prediction_drift": {
            "enabled": params.monitoring.prediction_drift_enabled,
            "drift_detected": pred_drift_detected,
            "drift_score": pred_drift_score,
        },
        "retrain_recommended": data_drift_detected or pred_drift_detected,
    }


def run_drift_check(
    params: ParamsConfig,
    monitoring_dir: Path = Path("reports/monitoring"),
) -> dict[str, Any]:
    """Load reference.parquet & current.parquet, run Tier 1 + Tier 2, save HTML + verdict JSON."""
    ref_df = pd.read_parquet(monitoring_dir / "reference.parquet")
    cur_df = pd.read_parquet(monitoring_dir / "current.parquet")

    html_path = monitoring_dir / "drift_report.html"
    verdict_path = monitoring_dir / "drift_verdict.json"
    verdict = evaluate_drift(ref_df, cur_df, params, html_out=html_path)
    verdict_path.write_text(json.dumps(verdict, indent=2), encoding="utf-8")

    t1 = verdict["tier_1_data_drift"]
    t2 = verdict["tier_2_prediction_drift"]
    print(
        f"[drift] Tier1 data_drift={t1['drift_detected']} "
        f"({t1['drifted_feature_count']}/{t1['total_features']} = "
        f"{t1['drifted_feature_share']:.2%} vs thr {t1['drift_share_threshold']:.0%}) | "
        f"Tier2 pred_drift={t2['drift_detected']} | "
        f"retrain_recommended={verdict['retrain_recommended']}"
    )
    return verdict


def main() -> None:
    run_drift_check(load_params())


if __name__ == "__main__":
    main()
