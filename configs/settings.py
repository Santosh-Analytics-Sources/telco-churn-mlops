"""Pydantic v2 validation for params.yaml and runtime environment variables."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

DEFAULT_RAW_DATA_URL = (
    "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/"
    "master/data/Telco-Customer-Churn.csv"
)


class _StrictModel(BaseModel):
    # Reject unknown keys so typos or static classification_threshold fail fast
    model_config = ConfigDict(extra="forbid")


class DataConfig(_StrictModel):
    raw_path: Path
    processed_dir: Path
    target_col: str
    positive_label: str
    drop_cols: list[str]
    audit_cols: list[str]


class FeaturesConfig(_StrictModel):
    numeric_cols: list[str]
    categorical_cols: list[str]

    @property
    def all_cols(self) -> list[str]:
        return [*self.numeric_cols, *self.categorical_cols]


class SplitConfig(_StrictModel):
    test_size: float = Field(gt=0.0, lt=0.5)
    n_splits: int = Field(ge=2, le=10)
    seed: int


class TuningConfig(_StrictModel):
    n_trials: int = Field(ge=1)
    timeout_sec: int = Field(ge=10)
    sampler_seed: int
    model_family: Literal["dummy", "logreg", "lightgbm"]
    use_class_weights: bool


class RiskBandsConfig(_StrictModel):
    low_max: float = Field(gt=0.0, lt=1.0)
    medium_max: float = Field(gt=0.0, lt=1.0)

    @model_validator(mode="after")
    def _validate_order(self) -> RiskBandsConfig:
        # Ensure LOW < MEDIUM < HIGH thresholds stay strictly ordered
        if self.low_max >= self.medium_max:
            raise ValueError("risk_bands.low_max must be strictly less than medium_max")
        return self


class EvaluationConfig(_StrictModel):
    # Policy-driven OOF threshold config (never hardcode a static 0.50 cutoff)
    primary_metric: Literal["average_precision", "roc_auc", "f1"]
    threshold_strategy: Literal["target_recall"]
    target_recall: float = Field(gt=0.0, lt=1.0)
    min_precision: float = Field(gt=0.0, lt=1.0)
    fallback_threshold: float = Field(gt=0.0, lt=1.0)
    risk_bands: RiskBandsConfig


class PromotionConfig(_StrictModel):
    min_pr_auc: float = Field(gt=0.0, lt=1.0)
    min_recall: float = Field(gt=0.0, lt=1.0)
    min_precision: float = Field(gt=0.0, lt=1.0)
    min_improvement: float = Field(ge=0.0, lt=1.0)


class ServingConfig(_StrictModel):
    model_name: str
    champion_alias: str
    fail_on_model_load_error: bool
    max_batch_rows: int = Field(ge=1)
    max_upload_mb: int = Field(ge=1)


class MonitoringConfig(_StrictModel):
    drift_share_threshold: float = Field(gt=0.0, le=1.0)
    prediction_drift_enabled: bool
    performance_monitoring_enabled: bool
    min_samples_for_evaluation: int = Field(ge=1)
    max_recall_drop: float = Field(gt=0.0, lt=1.0)


class LoggingConfig(_StrictModel):
    log_raw_features: bool
    log_predictions: bool
    log_model_version: bool


class ParamsConfig(_StrictModel):
    data: DataConfig
    features: FeaturesConfig
    split: SplitConfig
    tuning: TuningConfig
    evaluation: EvaluationConfig
    promotion: PromotionConfig
    serving: ServingConfig
    monitoring: MonitoringConfig
    logging: LoggingConfig


class EnvSettings(BaseSettings):
    """Runtime environment configuration (never hardcode secrets in params.yaml)."""

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    telco_raw_data_url: str = Field(default=DEFAULT_RAW_DATA_URL, alias="TELCO_RAW_DATA_URL")
    mlflow_tracking_uri: str | None = Field(default=None, alias="MLFLOW_TRACKING_URI")
    dagshub_token: str | None = Field(default=None, alias="DAGSHUB_TOKEN")
    model_version: int | None = Field(default=None, alias="MODEL_VERSION", ge=1)
    api_base_url: str = Field(default="http://localhost:8000", alias="API_BASE_URL")


def load_params(path: Path = Path("params.yaml")) -> ParamsConfig:
    """Load and validate params.yaml into a strongly typed ParamsConfig."""
    with path.open("r", encoding="utf-8") as handle:
        raw = yaml.safe_load(handle)
    # Validate every section upfront before running any pipeline stage
    return ParamsConfig.model_validate(raw)


def load_env() -> EnvSettings:
    """Load runtime environment variables."""
    return EnvSettings()
