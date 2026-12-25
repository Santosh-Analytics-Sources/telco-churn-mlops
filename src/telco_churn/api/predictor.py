"""Immutable MODEL_VERSION model loader and predictor (zero silent stub fallback)."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
import shap
from mlflow.tracking import MlflowClient
from sklearn.pipeline import Pipeline

from configs.settings import EnvSettings, ParamsConfig, RiskBandsConfig
from telco_churn.contracts.features import ALL_FEATURES, CustomerFeatures
from telco_churn.contracts.prediction import TopDriver, assign_risk_band
from telco_churn.features.build_pipeline import get_feature_names
from telco_churn.models.tune import DEFAULT_LOCAL_TRACKING_URI


def _model_uri(model_name: str, version: str, source: str) -> str:
    """Pick where to load the model files from.

    A local SQLite MLflow store records ABSOLUTE paths (e.g. D:/.../mlruns/...), which do
    not exist inside Docker. So if the model's files are in ./mlruns (true locally and in
    the container, where mlruns/ is mounted), load them from there directly. Otherwise
    (e.g. a remote DagsHub MLflow server) use the normal registry URI.
    """
    local_dir = Path("mlruns") / "models" / source.removeprefix("models:/") / "artifacts"
    if source.startswith("models:/") and local_dir.exists():
        return str(local_dir)
    return f"models:/{model_name}/{version}"


@dataclass
class ModelPredictor:
    """Wraps a pinned MLflow sklearn Pipeline + its persisted OOF classification threshold."""

    pipeline: Pipeline | None = None
    model_version: str | None = None
    threshold: float | None = None
    load_error: str | None = None
    _explainer: Any = field(default=None, repr=False)
    _feature_names: list[str] = field(default_factory=list, repr=False)

    @property
    def is_ready(self) -> bool:
        return (
            self.pipeline is not None
            and self.model_version is not None
            and self.threshold is not None
        )

    def load_pinned_model(self, params: ParamsConfig, env: EnvSettings) -> None:
        """Load exact models:/<model_name>/<MODEL_VERSION> artifact; never fall back to a stub."""
        # Fail closed when MODEL_VERSION is omitted so /ready returns 503 instead of a stub
        if env.model_version is None:
            self.load_error = (
                "MODEL_VERSION env var is not set. Resolve @champion to an integer "
                "MODEL_VERSION before starting the API."
            )
            return

        uri = env.mlflow_tracking_uri or DEFAULT_LOCAL_TRACKING_URI
        mlflow.set_tracking_uri(uri)
        model_name = params.serving.model_name
        version_str = str(env.model_version)

        try:
            client = MlflowClient(tracking_uri=uri)
            # Fetch exact immutable integer version and its persisted OOF threshold tag
            mv = client.get_model_version(name=model_name, version=version_str)
            raw_thr = mv.tags.get("threshold")
            if raw_thr is None:
                raise ValueError(
                    f"Model {model_name} v{version_str} is missing required 'threshold' tag."
                )
            loaded = mlflow.sklearn.load_model(_model_uri(model_name, version_str, mv.source or ""))
            self.pipeline = loaded
            self.model_version = version_str
            self.threshold = float(raw_thr)
            self.load_error = None
            self._init_explainer(loaded)
        except Exception as exc:
            # Clear state on failure so readiness probes stay fail-closed (HTTP 503)
            self.pipeline = None
            self.model_version = None
            self.threshold = None
            self.load_error = f"Failed to load {model_name} v{version_str}: {exc}"

    def _init_explainer(self, pipeline: Pipeline) -> None:
        """Build a TreeExplainer once at startup; fall back cleanly for non-tree estimators."""
        try:
            preprocessor = pipeline.named_steps["preprocessor"]
            model = pipeline.named_steps["model"]
            self._feature_names = get_feature_names(preprocessor)
            self._explainer = shap.TreeExplainer(model)
        except Exception:
            self._explainer = None
            self._feature_names = []

    def _compute_top_drivers(self, row_df: pd.DataFrame, top_k: int = 5) -> list[TopDriver]:
        """Return top-K signed local SHAP impacts for a single scored customer row."""
        if self.pipeline is None or self._explainer is None:
            return []
        try:
            X_trans = self.pipeline.named_steps["preprocessor"].transform(row_df)
            raw_vals = self._explainer.shap_values(X_trans)
            # Handle SHAP return shape differences across versions (list vs 3D vs 2D)
            if isinstance(raw_vals, list):
                vals = np.asarray(raw_vals[1], dtype=float)[0]
            else:
                arr = np.asarray(raw_vals, dtype=float)
                vals = arr[0, :, 1] if arr.ndim == 3 else arr[0]
            order = np.argsort(np.abs(vals))[::-1][:top_k]
            return [
                TopDriver(feature=self._feature_names[i], impact=round(float(vals[i]), 4))
                for i in order
            ]
        except Exception:
            return []

    def predict_one(
        self,
        features: CustomerFeatures,
        risk_bands: RiskBandsConfig,
    ) -> tuple[float, bool, str, list[TopDriver]]:
        """Score a single validated 9-feature customer payload."""
        if not self.is_ready or self.pipeline is None or self.threshold is None:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        # Reindex to canonical ALL_FEATURES order to enforce strict train/serve parity
        row_df = pd.DataFrame([features.model_dump()])[list(ALL_FEATURES)]
        prob = float(self.pipeline.predict_proba(row_df)[0, 1])
        predicted = prob >= self.threshold
        band = assign_risk_band(prob, risk_bands.low_max, risk_bands.medium_max)
        drivers = self._compute_top_drivers(row_df)
        return round(prob, 4), predicted, band, drivers

    def predict_batch(
        self,
        df: pd.DataFrame,
        risk_bands: RiskBandsConfig,
    ) -> pd.DataFrame:
        """Score a validated batch DataFrame and append probability, churn flag, band, version."""
        if not self.is_ready or self.pipeline is None or self.threshold is None:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        probs = self.pipeline.predict_proba(df[list(ALL_FEATURES)])[:, 1]
        scored = df.copy()
        scored["churn_probability"] = np.round(probs, 4)
        scored["predicted_churn"] = probs >= self.threshold
        scored["risk_band"] = [
            assign_risk_band(float(p), risk_bands.low_max, risk_bands.medium_max) for p in probs
        ]
        scored["model_version"] = self.model_version
        return scored
