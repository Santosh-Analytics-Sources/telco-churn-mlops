"""Unit tests for params.yaml Pydantic validation and frozen contract rules."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

from configs.settings import ParamsConfig, load_params


def test_params_yaml_loads_and_obeys_frozen_rules() -> None:
    # Guard core v1.1 contracts: 80/20 split, OOF threshold, drift_share=0.30, fail-closed API
    params = load_params(Path("params.yaml"))

    assert params.split.test_size == 0.20
    assert params.evaluation.threshold_strategy == "target_recall"
    assert params.evaluation.target_recall == 0.65
    assert params.evaluation.min_precision == 0.45
    assert params.monitoring.drift_share_threshold == 0.30
    assert params.serving.fail_on_model_load_error is True
    assert params.logging.log_raw_features is False
    assert not hasattr(params.evaluation, "classification_threshold")


def test_params_rejects_static_classification_threshold() -> None:
    # extra='forbid' must block re-introducing a hardcoded classification_threshold
    raw = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    raw["evaluation"]["classification_threshold"] = 0.50

    with pytest.raises(ValidationError):
        ParamsConfig.model_validate(raw)


def test_params_rejects_inverted_risk_bands() -> None:
    raw = yaml.safe_load(Path("params.yaml").read_text(encoding="utf-8"))
    raw["evaluation"]["risk_bands"] = {"low_max": 0.70, "medium_max": 0.50}

    with pytest.raises(ValidationError):
        ParamsConfig.model_validate(raw)
