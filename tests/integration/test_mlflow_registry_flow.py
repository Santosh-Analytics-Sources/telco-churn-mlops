"""Integration test exercising MLflow SQLite registry: register -> @champion -> pinned API load."""

from __future__ import annotations

import json
from pathlib import Path

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from configs.settings import load_env, load_params
from telco_churn.api.app import create_app
from telco_churn.api.predictor import ModelPredictor
from telco_churn.contracts.features import ALL_FEATURES
from telco_churn.features.build_pipeline import build_model_pipeline
from telco_churn.models.register import resolve_champion_version, run_register


def _sample_rows() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {
                "tenure": 2,
                "MonthlyCharges": 90.0,
                "TotalCharges": 180.0,
                "Contract": "Month-to-month",
                "InternetService": "Fiber optic",
                "OnlineSecurity": "No",
                "TechSupport": "No",
                "PaymentMethod": "Electronic check",
                "PaperlessBilling": "Yes",
            },
            {
                "tenure": 60,
                "MonthlyCharges": 45.0,
                "TotalCharges": 2700.0,
                "Contract": "Two year",
                "InternetService": "DSL",
                "OnlineSecurity": "Yes",
                "TechSupport": "Yes",
                "PaymentMethod": "Credit card (automatic)",
                "PaperlessBilling": "No",
            },
        ]
    )[list(ALL_FEATURES)]


def _write_eval_artifacts(eval_dir: Path, run_id: str, pr_auc: float) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    dummy = {
        "pr_auc": 0.26,
        "roc_auc": 0.50,
        "recall": 0.0,
        "precision": 0.0,
        "f1": 0.0,
        "accuracy": 0.73,
    }
    lgb = {
        "pr_auc": pr_auc,
        "roc_auc": 0.84,
        "recall": 0.75,
        "precision": 0.54,
        "f1": 0.63,
        "accuracy": 0.76,
    }
    metrics = {
        "run_id": run_id,
        "model_uri": f"runs:/{run_id}/model",
        "selected_threshold": 0.5124,
        "oof_pr_auc": pr_auc,
        "dummy": dummy,
        "logreg": lgb,
        "lightgbm": lgb,
    }
    slice_audit = {
        "Contract": {
            "Month-to-month": {
                "count": 100,
                "positive_rate": 0.42,
                "recall": 0.80,
                "precision": 0.55,
                "fpr": 0.25,
            }
        }
    }
    (eval_dir / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")
    (eval_dir / "slice_audit.json").write_text(json.dumps(slice_audit), encoding="utf-8")


def test_mlflow_sqlite_register_resolve_load_and_protect_champion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Isolate an ephemeral SQLite MLflow registry inside pytest's tmp_path
    tracking_uri = f"sqlite:///{tmp_path.as_posix()}/mlflow.db"
    monkeypatch.setenv("MLFLOW_TRACKING_URI", tracking_uri)
    monkeypatch.setenv("MODEL_VERSION", "1")

    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment("test-registry-flow")

    df = _sample_rows()
    pipe = build_model_pipeline(LogisticRegression(random_state=42)).fit(df, np.array([1, 0]))

    with mlflow.start_run(run_name="cand-v1") as run_v1:
        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        run_id_v1 = run_v1.info.run_id

    params = load_params(Path("params.yaml"))
    eval_dir = tmp_path / "eval"
    card_path = tmp_path / "MODEL_CARD.md"
    _write_eval_artifacts(eval_dir, run_id_v1, pr_auc=0.67)

    # First strong model passes all floors and becomes @champion v1
    res_v1 = run_register(params, eval_dir=eval_dir, model_card_path=card_path)
    assert res_v1["version"] == "1"
    assert res_v1["alias"] == "champion"
    assert res_v1["gate_passed"] is True
    assert resolve_champion_version(params) == 1
    assert card_path.exists()

    # Load exact pinned MODEL_VERSION=1 through ModelPredictor and serve via FastAPI
    predictor = ModelPredictor()
    predictor.load_pinned_model(params, load_env())
    assert predictor.is_ready is True
    assert predictor.model_version == "1"
    assert predictor.threshold == 0.5124

    app = create_app(params=params, predictor=predictor)
    with TestClient(app) as client:
        assert client.get("/ready").status_code == 200
        resp = client.post("/predict", json=df.iloc[0].to_dict())
        assert resp.status_code == 200
        assert resp.json()["model_version"] == "1"

    # Second weaker candidate must become @challenger and leave @champion pinned at v1
    with mlflow.start_run(run_name="cand-v2-weak") as run_v2:
        mlflow.sklearn.log_model(
            pipe,
            artifact_path="model",
            serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE,
        )
        run_id_v2 = run_v2.info.run_id

    _write_eval_artifacts(eval_dir, run_id_v2, pr_auc=0.671)  # < 0.67 + 0.005 min_improvement
    res_v2 = run_register(params, eval_dir=eval_dir, model_card_path=card_path)
    assert res_v2["version"] == "2"
    assert res_v2["alias"] == "challenger"
    assert res_v2["gate_passed"] is False
    assert resolve_champion_version(params) == 1
