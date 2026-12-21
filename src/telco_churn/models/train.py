"""Train Dummy -> LogReg -> tuned LightGBM, evaluate ONCE on holdout, log SHAP & reference data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib

# Headless backend for non-interactive CI/container plotting
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline

from configs.settings import ParamsConfig, load_params
from telco_churn.features.build_pipeline import build_model_pipeline, get_feature_names
from telco_churn.models.evaluate import (
    compute_business_impact,
    compute_classification_metrics,
    compute_slice_audit,
    save_calibration_curve_plot,
    save_confusion_matrix_plot,
    save_threshold_curve_plot,
)
from telco_churn.models.tune import configure_mlflow


def _save_shap_bar_plot(
    pipeline: Pipeline,
    X_sample: pd.DataFrame,
    out_path: Path,
    top_k: int = 12,
) -> list[dict[str, float | str]]:
    """Compute SHAP global feature importances for the tuned LightGBM pipeline and save bar PNG."""
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    X_trans = preprocessor.transform(X_sample)
    feature_names = get_feature_names(preprocessor)

    # Normalize SHAP output across versions (list of 2 arrays, 3D tensor, or 2D class-1 matrix)
    explainer = shap.TreeExplainer(model)
    raw_values = explainer.shap_values(X_trans)
    if isinstance(raw_values, list):
        shap_arr = np.asarray(raw_values[1], dtype=float)
    else:
        arr = np.asarray(raw_values, dtype=float)
        shap_arr = arr[:, :, 1] if arr.ndim == 3 else arr

    mean_abs = np.abs(shap_arr).mean(axis=0)
    order = np.argsort(mean_abs)[::-1][:top_k]
    top_names = [feature_names[i] for i in order]
    top_vals = [float(mean_abs[i]) for i in order]

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.barh(top_names[::-1], top_vals[::-1], color="#1f77b4")
    ax.set_xlabel("Mean |SHAP value| (impact on churn log-odds)")
    ax.set_title("Top Global Churn Drivers (LightGBM SHAP)")
    fig.tight_layout()
    fig.savefig(out_path, dpi=140)
    plt.close(fig)

    return [
        {"feature": name, "mean_abs_shap": round(val, 4)}
        for name, val in zip(top_names, top_vals, strict=True)
    ]


def run_train_eval(
    params: ParamsConfig,
    best_params_path: Path = Path("reports/best_params.json"),
    eval_dir: Path = Path("reports/evaluation"),
    monitoring_dir: Path = Path("reports/monitoring"),
) -> dict[str, Any]:
    """Evaluate Dummy, LogReg, and tuned LightGBM once on the untouched 20% holdout test set."""
    configure_mlflow()
    train_df = pd.read_parquet(params.data.processed_dir / "train.parquet")
    test_df = pd.read_parquet(params.data.processed_dir / "test.parquet")
    best_cfg = json.loads(best_params_path.read_text(encoding="utf-8"))

    feature_cols = params.features.all_cols
    target_col = params.data.target_col
    X_train, y_train = train_df[feature_cols], train_df[target_col].astype(int)
    X_test, y_test = test_df[feature_cols], test_df[target_col].astype(int)
    # Load the OOF-derived operating threshold (never fitted on test_df)
    threshold = float(best_cfg["threshold"])

    # 1. Dummy baseline (exposes ~73% accuracy trap with 0% churn recall)
    dummy_pipe = build_model_pipeline(
        DummyClassifier(strategy="most_frequent"),
        params.features.numeric_cols,
        params.features.categorical_cols,
    ).fit(X_train, y_train)
    dummy_metrics = compute_classification_metrics(
        y_test, dummy_pipe.predict_proba(X_test)[:, 1], threshold=0.50
    )

    # 2. Balanced Logistic Regression baseline
    logreg_pipe = build_model_pipeline(
        LogisticRegression(
            class_weight="balanced" if params.tuning.use_class_weights else None,
            max_iter=1000,
            random_state=params.split.seed,
        ),
        params.features.numeric_cols,
        params.features.categorical_cols,
    ).fit(X_train, y_train)
    logreg_metrics = compute_classification_metrics(
        y_test, logreg_pipe.predict_proba(X_test)[:, 1], threshold=0.50
    )

    # 3. Optuna-tuned LightGBM candidate
    lgbm_model = LGBMClassifier(
        objective="binary",
        random_state=params.split.seed,
        n_jobs=-1,
        verbose=-1,
        **best_cfg["best_params"],
    )
    lgbm_pipe = build_model_pipeline(
        lgbm_model,
        params.features.numeric_cols,
        params.features.categorical_cols,
    ).fit(X_train, y_train)
    lgbm_probs = lgbm_pipe.predict_proba(X_test)[:, 1]
    lgbm_metrics = compute_classification_metrics(y_test, lgbm_probs, threshold=threshold)

    eval_dir.mkdir(parents=True, exist_ok=True)
    monitoring_dir.mkdir(parents=True, exist_ok=True)
    cm_path = save_confusion_matrix_plot(
        y_test, lgbm_probs, threshold, eval_dir / "confusion_matrix.png"
    )
    cal_path = save_calibration_curve_plot(y_test, lgbm_probs, eval_dir / "calibration_curve.png")
    thr_path = save_threshold_curve_plot(
        y_test,
        lgbm_probs,
        selected_threshold=threshold,
        target_recall=params.evaluation.target_recall,
        min_precision=params.evaluation.min_precision,
        out_path=eval_dir / "threshold_curve.png",
    )
    business_impact = compute_business_impact(y_test, lgbm_probs, threshold)
    top_drivers = _save_shap_bar_plot(
        lgbm_pipe, X_test.iloc[: min(300, len(X_test))], eval_dir / "shap.png"
    )
    slice_audit = compute_slice_audit(
        test_df, y_test, lgbm_probs, threshold, slice_cols=("Contract", "SeniorCitizen")
    )

    # Persist reference dataset for Episode 6 3-tier drift monitoring
    ref_df = test_df[feature_cols].copy()
    ref_df["predicted_probability"] = lgbm_probs
    ref_df["predicted_churn"] = (lgbm_probs >= threshold).astype(int)
    ref_df[target_col] = y_test.to_numpy()
    ref_df.to_parquet(monitoring_dir / "reference.parquet", index=False)

    with mlflow.start_run(run_name="train-eval-lightgbm") as run:
        mlflow.log_params(best_cfg["best_params"])
        mlflow.log_param("oof_threshold", threshold)
        mlflow.log_metrics({f"holdout_{k}": v for k, v in lgbm_metrics.items()})
        mlflow.log_metrics({f"dummy_{k}": v for k, v in dummy_metrics.items()})
        mlflow.log_metrics({f"logreg_{k}": v for k, v in logreg_metrics.items()})
        mlflow.log_artifact(str(cm_path), artifact_path="evaluation")
        mlflow.log_artifact(str(cal_path), artifact_path="evaluation")
        mlflow.log_artifact(str(thr_path), artifact_path="evaluation")
        mlflow.log_artifact(str(eval_dir / "shap.png"), artifact_path="evaluation")
        mlflow.log_dict(
            {
                "threshold": threshold,
                "model_family": "lightgbm",
                "feature_cols": feature_cols,
                "top_drivers": top_drivers[:5],
            },
            "model_metadata.json",
        )
        # Cloudpickle avoids MLflow 3 skops untrusted numpy.dtype errors on sklearn Pipelines
        mlflow.sklearn.log_model(
            lgbm_pipe,
            artifact_path="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        run_id = run.info.run_id

    metrics_payload: dict[str, Any] = {
        "run_id": run_id,
        "model_uri": f"runs:/{run_id}/model",
        "selected_threshold": threshold,
        "oof_pr_auc": best_cfg["oof_pr_auc"],
        "dummy": dummy_metrics,
        "logreg": logreg_metrics,
        "lightgbm": lgbm_metrics,
        "business_impact_illustrative": business_impact,
        "top_drivers": top_drivers[:5],
    }
    (eval_dir / "metrics.json").write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    (eval_dir / "slice_audit.json").write_text(json.dumps(slice_audit, indent=2), encoding="utf-8")

    print(
        f"[train] Dummy acc={dummy_metrics['accuracy']:.2%} "
        f"(recall={dummy_metrics['recall']:.2%}) | "
        f"LogReg PR-AUC={logreg_metrics['pr_auc']:.4f} | "
        f"LightGBM PR-AUC={lgbm_metrics['pr_auc']:.4f}, Recall={lgbm_metrics['recall']:.4f}, "
        f"Precision={lgbm_metrics['precision']:.4f} @ thr={threshold:.4f}"
    )
    return metrics_payload


def main() -> None:
    run_train_eval(load_params())


if __name__ == "__main__":
    main()
