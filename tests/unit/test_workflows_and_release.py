"""Contract tests for 3-workflow CI/CT/CD YAML files and render.yaml Blueprint."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


def _load_yaml(path: str) -> dict[str, Any]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_all_three_workflows_have_least_privilege_permissions() -> None:
    for wf_path in (
        ".github/workflows/ci.yml",
        ".github/workflows/train.yml",
        ".github/workflows/release.yml",
    ):
        wf = _load_yaml(wf_path)
        assert "permissions" in wf, f"{wf_path} missing top-level permissions"
        assert wf["permissions"].get("contents") == "read"


def test_ci_workflow_enforces_quality_uv_audit_and_trivy() -> None:
    text = Path(".github/workflows/ci.yml").read_text(encoding="utf-8")
    assert "uv sync --frozen" in text
    assert "uv run ruff check ." in text
    assert "uv run mypy src configs" in text
    assert "uv audit" in text
    assert "uv run pytest" in text
    assert "aquasecurity/trivy-action@" in text


def test_train_workflow_runs_dvc_repro_and_cml() -> None:
    text = Path(".github/workflows/train.yml").read_text(encoding="utf-8")
    assert "uv run dvc repro train_eval" in text
    assert "uv run dvc repro" in text
    assert "iterative/setup-cml@" in text
    assert "cml comment create" in text
    assert "confusion_matrix.png" in text
    assert "shap.png" in text


def test_release_workflow_resolves_immutable_model_version_and_smoke_tests_render() -> None:
    # Guard against secrets-in-if syntax bug and enforce GHCR + /ready version verification
    wf = _load_yaml(".github/workflows/release.yml")
    text = Path(".github/workflows/release.yml").read_text(encoding="utf-8")
    # PyYAML parses unquoted 'on:' as boolean True
    triggers = wf.get("on") or wf.get(True)
    assert "workflow_dispatch" in triggers
    assert "model_version" in triggers["workflow_dispatch"]["inputs"]
    assert "if: ${{ secrets." not in text
    assert "--resolve-champion" in text
    assert "ghcr.io" in text
    assert "/ready" in text
    assert "EXPECTED_VERSION" in text


def test_render_blueprint_defines_api_and_ui_without_hardcoded_secrets() -> None:
    # Blueprint must deploy prebuilt GHCR images, probe /ready, and keep secrets sync: false
    render = _load_yaml("render.yaml")
    names = {svc["name"] for svc in render["services"]}
    assert names == {"telco-churn-api", "telco-churn-ui"}
    api_svc = next(svc for svc in render["services"] if svc["name"] == "telco-churn-api")
    assert api_svc["runtime"] == "image"
    assert "ghcr.io" in api_svc["image"]["url"]
    assert api_svc["healthCheckPath"] == "/ready"
    env_map = {item["key"]: item for item in api_svc["envVars"]}
    assert env_map["MODEL_VERSION"]["sync"] is False
    assert env_map["MLFLOW_TRACKING_PASSWORD"]["sync"] is False
