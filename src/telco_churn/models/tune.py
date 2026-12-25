"""Optuna TPE hyperparameter tuning + OOF threshold selection strictly on train.parquet."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import mlflow
import numpy as np
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold

from configs.settings import ParamsConfig, load_env, load_params
from telco_churn.features.build_pipeline import build_model_pipeline
from telco_churn.models.threshold import select_oof_threshold

optuna.logging.set_verbosity(optuna.logging.WARNING)
DEFAULT_LOCAL_TRACKING_URI = "sqlite:///mlflow.db"


def configure_mlflow(experiment_name: str = "telco-churn-mlops") -> str:
    """Point MLflow at DagsHub/remote URI if set, else local SQLite store (relative mlruns)."""
    uri = load_env().mlflow_tracking_uri or DEFAULT_LOCAL_TRACKING_URI
    mlflow.set_tracking_uri(uri)
    # Keep local artifacts in ./mlruns (MLflow stores the absolute path; the API maps it
    # back to ./mlruns so the same files also load inside Docker, see api/predictor.py)
    if uri == DEFAULT_LOCAL_TRACKING_URI and mlflow.get_experiment_by_name(experiment_name) is None:
        mlflow.create_experiment(experiment_name, artifact_location="./mlruns")
    mlflow.set_experiment(experiment_name)
    return uri


def _build_lgbm(hp: dict[str, Any], seed: int) -> LGBMClassifier:
    return LGBMClassifier(
        objective="binary",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
        **hp,
    )


def _compute_oof_probs(
    X: pd.DataFrame,
    y: pd.Series,
    hp: dict[str, Any],
    params: ParamsConfig,
) -> np.ndarray:
    """Fit preprocessor + LightGBM independently inside each CV fold to get leak-free OOF probs."""
    cv = StratifiedKFold(
        n_splits=params.split.n_splits,
        shuffle=True,
        random_state=params.split.seed,
    )
    oof = np.zeros(len(X), dtype=float)
    # Each row gets a prediction from a model that never saw it during training or preprocessing
    for train_idx, val_idx in cv.split(X, y):
        pipe = build_model_pipeline(
            estimator=_build_lgbm(hp, seed=params.split.seed),
            numeric_cols=params.features.numeric_cols,
            categorical_cols=params.features.categorical_cols,
        )
        pipe.fit(X.iloc[train_idx], y.iloc[train_idx])
        oof[val_idx] = pipe.predict_proba(X.iloc[val_idx])[:, 1]
    return oof


def run_tuning(
    params: ParamsConfig,
    out_path: Path = Path("reports/best_params.json"),
) -> dict[str, Any]:
    """Tune LightGBM via Optuna TPE on train.parquet only and fit OOF threshold policy."""
    configure_mlflow()
    train_df = pd.read_parquet(params.data.processed_dir / "train.parquet")
    X_train = train_df[params.features.all_cols]
    y_train = train_df[params.data.target_col].astype(int)

    # Compute majority/minority class ratio (~2.77) to bound scale_pos_weight search range
    pos_ratio = float((y_train == 0).sum() / max(int((y_train == 1).sum()), 1))
    # Seeded TPE sampler: Optuna learns from past trials, and the same seed gives the same result
    sampler = optuna.samplers.TPESampler(seed=params.tuning.sampler_seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    with mlflow.start_run(run_name="optuna-lgbm-tuning"):
        mlflow.log_params({"n_trials": params.tuning.n_trials, "n_splits": params.split.n_splits})

        def objective(trial: optuna.Trial) -> float:
            hp: dict[str, Any] = {
                "n_estimators": trial.suggest_int("n_estimators", 80, 300),
                "learning_rate": trial.suggest_float("learning_rate", 0.02, 0.15, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 15, 63),
                "min_child_samples": trial.suggest_int("min_child_samples", 15, 80),
                "subsample": trial.suggest_float("subsample", 0.7, 1.0),
                "colsample_bytree": trial.suggest_float("colsample_bytree", 0.7, 1.0),
                "reg_lambda": trial.suggest_float("reg_lambda", 1e-2, 10.0, log=True),
                "scale_pos_weight": (
                    trial.suggest_float("scale_pos_weight", 1.0, max(pos_ratio * 1.3, 2.0))
                    if params.tuning.use_class_weights
                    else 1.0
                ),
            }
            oof = _compute_oof_probs(X_train, y_train, hp, params)
            score = float(average_precision_score(y_train, oof))
            # Log each Optuna trial as a nested MLflow run for easy comparison in the UI
            with mlflow.start_run(run_name=f"trial-{trial.number:02d}", nested=True):
                mlflow.log_params(hp)
                mlflow.log_metric("oof_pr_auc", score)
            return score

        study.optimize(
            objective,
            n_trials=params.tuning.n_trials,
            timeout=params.tuning.timeout_sec,
        )

        best_hp = dict(study.best_params)
        if not params.tuning.use_class_weights:
            best_hp["scale_pos_weight"] = 1.0

        # Recompute winning OOF probabilities once and pick the operating threshold leak-free
        best_oof = _compute_oof_probs(X_train, y_train, best_hp, params)
        oof_pr_auc = round(float(average_precision_score(y_train, best_oof)), 4)
        threshold_res = select_oof_threshold(
            y_true=y_train,
            y_prob=best_oof,
            target_recall=params.evaluation.target_recall,
            min_precision=params.evaluation.min_precision,
            fallback_threshold=params.evaluation.fallback_threshold,
        )
        mlflow.log_metric("best_oof_pr_auc", oof_pr_auc)
        mlflow.log_metric("selected_oof_threshold", threshold_res.threshold)

    payload: dict[str, Any] = {
        "model_family": params.tuning.model_family,
        "best_params": best_hp,
        "oof_pr_auc": oof_pr_auc,
        **threshold_res.to_dict(),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(
        f"[tune] Best OOF PR-AUC={oof_pr_auc:.4f} | OOF threshold={threshold_res.threshold:.4f} "
        f"(recall={threshold_res.oof_recall:.4f}, precision={threshold_res.oof_precision:.4f})"
    )
    return payload


def main() -> None:
    run_tuning(load_params())


if __name__ == "__main__":
    main()
