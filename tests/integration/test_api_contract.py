"""FastAPI contract tests: fail-closed /ready, 9-field /predict, batch limits, no /train."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from configs.settings import load_params
from telco_churn.api.app import create_app
from telco_churn.api.predictor import ModelPredictor
from telco_churn.contracts.features import ALL_FEATURES
from telco_churn.features.build_pipeline import build_model_pipeline


def _sample_payload() -> dict[str, object]:
    return {
        "tenure": 3,
        "MonthlyCharges": 89.5,
        "TotalCharges": 268.5,
        "Contract": "Month-to-month",
        "InternetService": "Fiber optic",
        "OnlineSecurity": "No",
        "TechSupport": "No",
        "PaymentMethod": "Electronic check",
        "PaperlessBilling": "Yes",
    }


def _ready_predictor() -> ModelPredictor:
    # Build a tiny in-memory sklearn Pipeline so API tests run without MLflow I/O
    rows = [
        _sample_payload(),
        {
            **_sample_payload(),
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
    df = pd.DataFrame(rows)[list(ALL_FEATURES)]
    pipe = build_model_pipeline(LogisticRegression(random_state=42)).fit(df, np.array([1, 0]))
    return ModelPredictor(pipeline=pipe, model_version="1", threshold=0.5124)


def test_fail_closed_when_model_not_loaded_and_no_train_endpoint() -> None:
    # Unloaded service must keep /health 200 but fail /ready & /predict with 503 (no /train)
    unloaded = ModelPredictor(load_error="MODEL_VERSION not set")
    app = create_app(params=load_params(Path("params.yaml")), predictor=unloaded)

    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/ready").status_code == 503
        assert client.post("/predict", json=_sample_payload()).status_code == 503
        assert client.get("/train").status_code == 404


def test_predict_and_invalid_payload_return_expected_contracts() -> None:
    app = create_app(params=load_params(Path("params.yaml")), predictor=_ready_predictor())

    with TestClient(app) as client:
        ready = client.get("/ready")
        assert ready.status_code == 200
        ready_body = ready.json()
        assert ready_body["status"] == "ready"
        assert ready_body["model_version"] == "1"
        assert ready_body["threshold"] == 0.5124
        assert "app_version" in ready_body and "git_sha" in ready_body

        ok = client.post("/predict", json=_sample_payload())
        assert ok.status_code == 200
        body = ok.json()
        assert 0.0 <= body["churn_probability"] <= 1.0
        assert body["risk_band"] in {"LOW", "MEDIUM", "HIGH"}
        assert body["model_version"] == "1"
        assert body["threshold"] == 0.5124
        assert "request_id" in body and "timestamp_utc" in body

        # Invalid category must trigger FastAPI/Pydantic HTTP 422
        bad = client.post("/predict", json={**_sample_payload(), "Contract": "Weekly"})
        assert bad.status_code == 422


def test_predict_batch_scores_csv_and_enforces_limits() -> None:
    params = load_params(Path("params.yaml"))
    params.serving.max_batch_rows = 2
    app = create_app(params=params, predictor=_ready_predictor())

    with TestClient(app) as client:
        valid_csv = pd.DataFrame([_sample_payload(), _sample_payload()]).to_csv(index=False)
        resp = client.post(
            "/predict/batch",
            files={"file": ("customers.csv", valid_csv.encode("utf-8"), "text/csv")},
        )
        assert resp.status_code == 200
        scored = pd.read_csv(io.StringIO(resp.text))
        assert len(scored) == 2
        assert {"churn_probability", "predicted_churn", "risk_band", "model_version"}.issubset(
            scored.columns
        )

        # Missing required feature column -> 422
        missing_col_csv = pd.DataFrame([{"tenure": 5, "MonthlyCharges": 70.0}]).to_csv(index=False)
        resp_missing = client.post(
            "/predict/batch",
            files={"file": ("bad.csv", missing_col_csv.encode("utf-8"), "text/csv")},
        )
        assert resp_missing.status_code == 422

        # Exceeds max_batch_rows (2) -> 422
        too_many_csv = pd.DataFrame([_sample_payload()] * 3).to_csv(index=False)
        resp_limit = client.post(
            "/predict/batch",
            files={"file": ("big.csv", too_many_csv.encode("utf-8"), "text/csv")},
        )
        assert resp_limit.status_code == 422
