"""Promotion gate, MLflow @champion/@challenger registry aliases, and MODEL_CARD.md generator."""

from __future__ import annotations

import argparse
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import mlflow
from mlflow.exceptions import MlflowException
from mlflow.tracking import MlflowClient

from configs.settings import ParamsConfig, PromotionConfig, load_params
from telco_churn.models.tune import configure_mlflow


def evaluate_promotion_gate(
    candidate_metrics: dict[str, float],
    promotion: PromotionConfig,
    current_champion_pr_auc: float | None = None,
) -> tuple[bool, list[str]]:
    """Return (passed, reasons) against absolute metric floors and champion improvement delta."""
    # Enforce 3 absolute quality floors + relative improvement over existing @champion
    reasons: list[str] = []
    if candidate_metrics["pr_auc"] < promotion.min_pr_auc:
        reasons.append(f"PR-AUC {candidate_metrics['pr_auc']:.4f} < floor {promotion.min_pr_auc}")
    if candidate_metrics["recall"] < promotion.min_recall:
        reasons.append(f"Recall {candidate_metrics['recall']:.4f} < floor {promotion.min_recall}")
    if candidate_metrics["precision"] < promotion.min_precision:
        reasons.append(
            f"Precision {candidate_metrics['precision']:.4f} < floor {promotion.min_precision}"
        )
    if current_champion_pr_auc is not None:
        required = current_champion_pr_auc + promotion.min_improvement
        if candidate_metrics["pr_auc"] < required:
            reasons.append(
                f"PR-AUC {candidate_metrics['pr_auc']:.4f} did not beat @champion "
                f"{current_champion_pr_auc:.4f} + {promotion.min_improvement:.3f}"
            )
    return len(reasons) == 0, reasons


def _get_current_champion_pr_auc(
    client: MlflowClient,
    model_name: str,
    alias: str,
) -> tuple[str | None, float | None]:
    """Fetch existing @champion version and its tagged PR-AUC (None on first registration)."""
    try:
        mv = client.get_model_version_by_alias(model_name, alias)
    except MlflowException:
        return None, None
    raw = mv.tags.get("pr_auc")
    return str(mv.version), float(raw) if raw is not None else None


def _render_model_card(
    metrics: dict[str, Any],
    slice_audit: dict[str, Any],
    version: str,
    alias: str,
    gate_passed: bool,
    reasons: list[str],
) -> str:
    d, lr, lgb = metrics["dummy"], metrics["logreg"], metrics["lightgbm"]
    status = "PROMOTED to `@champion`" if gate_passed else f"BLOCKED (`@challenger`): {reasons}"
    slice_lines = []
    for col, groups in slice_audit.items():
        for val, stats in groups.items():
            pos = stats.get("positives", round(stats["count"] * stats["positive_rate"]))
            slice_lines.append(
                f"| `{col}={val}` | {stats['count']} | {pos} | {stats['positive_rate']:.2%} "
                f"| {stats['recall']:.2%} | {stats['precision']:.2%} | {stats['fpr']:.2%} |"
            )
    slice_table = "\n".join(slice_lines)

    def _row(label: str, m: dict[str, float], bold: bool = False) -> str:
        wrap = "**" if bold else ""
        vals = [m["pr_auc"], m["roc_auc"], m["recall"], m["precision"], m["f1"], m["accuracy"]]
        cells = " | ".join(f"{wrap}{v:.4f}{wrap}" for v in vals)
        return f"| {wrap}{label}{wrap} | {cells} |"

    model_rows = "\n".join(
        [
            _row("Dummy (`most_frequent`)", d),
            _row("LogisticRegression (`balanced`)", lr),
            _row("Optuna LightGBM", lgb, bold=True),
        ]
    )
    updated = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    return f"""# Model Card — `telco-churn-classifier`

- **Updated:** {updated}
- **Registered Version:** `v{version}` (`@{alias}`)
- **MLflow Run ID:** `{metrics["run_id"]}`
- **OOF Operating Threshold:** `{metrics["selected_threshold"]}`
- **Promotion Gate Status:** {status}

## Holdout Model Comparison (Untouched 20% Test Split)

| Model | PR-AUC | ROC-AUC | Recall | Precision | F1 | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{model_rows}

## Slice Fairness & Performance Audit

Demographics (`gender`, `SeniorCitizen`) and `customerID` are excluded from model features.
`SeniorCitizen` and `Contract` are audited on the untouched holdout split below:

| Slice | Count | Positives | Churn Rate | Recall | Precision | FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
{slice_table}

## Probability Calibration & Illustrative Business Impact
- **Brier Score (Holdout, raw LightGBM probabilities):** `{lgb.get("brier_score", "N/A")}`
- Probabilities reflect class-weighted LightGBM scores (`scale_pos_weight`) audited via
  `reports/evaluation/calibration_curve.png` (not post-hoc calibrated in v1).
- Illustrative retention economics (₹300 cost, ₹5,000 churn value, 20% save rate — illustrative
  assumptions, not IBM dataset figures) are logged in `reports/evaluation/metrics.json`.

## Known Limitations
- **Static Snapshot Dataset:** The IBM Telco dataset (~7,043 rows) is a static snapshot, not a
  chronological sequence. The 80/20 holdout evaluates held-out customers rather than future months;
  temporal production requires observation timestamps, feature windows, and temporal splits.
- **Fairness Caveat:** Excluding demographic columns (`gender`, `SeniorCitizen`) does **not**
  guarantee fairness because correlated proxy features can still encode group disparities.
- Operating threshold is tuned strictly on OOF predictions (`target_recall` + `min_precision`).
"""


def run_register(
    params: ParamsConfig,
    eval_dir: Path = Path("reports/evaluation"),
    model_card_path: Path = Path("docs/MODEL_CARD.md"),
) -> dict[str, Any]:
    """Register candidate model, enforce promotion gate, set alias, and update MODEL_CARD.md."""
    configure_mlflow()
    metrics = json.loads((eval_dir / "metrics.json").read_text(encoding="utf-8"))
    slice_audit = json.loads((eval_dir / "slice_audit.json").read_text(encoding="utf-8"))

    model_name = params.serving.model_name
    champion_alias = params.serving.champion_alias
    client = MlflowClient()

    champ_ver, champ_pr_auc = _get_current_champion_pr_auc(client, model_name, champion_alias)
    mv = mlflow.register_model(model_uri=metrics["model_uri"], name=model_name)
    lgb = metrics["lightgbm"]

    # Persist holdout metrics & OOF threshold as version tags so FastAPI loads them at startup
    client.set_model_version_tag(model_name, mv.version, "pr_auc", str(lgb["pr_auc"]))
    client.set_model_version_tag(model_name, mv.version, "recall", str(lgb["recall"]))
    client.set_model_version_tag(model_name, mv.version, "precision", str(lgb["precision"]))
    client.set_model_version_tag(
        model_name, mv.version, "threshold", str(metrics["selected_threshold"])
    )

    # Promote to @champion only if all 4 rules pass; otherwise quarantine as @challenger
    passed, reasons = evaluate_promotion_gate(lgb, params.promotion, champ_pr_auc)
    assigned_alias = champion_alias if passed else "challenger"
    client.set_registered_model_alias(model_name, assigned_alias, mv.version)

    model_card_path.parent.mkdir(parents=True, exist_ok=True)
    card_md = _render_model_card(
        metrics, slice_audit, str(mv.version), assigned_alias, passed, reasons
    )
    model_card_path.write_text(card_md, encoding="utf-8")

    print(
        f"[register] Registered {model_name} v{mv.version} -> @{assigned_alias} "
        f"(prev champion={champ_ver}, gate_passed={passed}, reasons={reasons})"
    )
    return {
        "model_name": model_name,
        "version": str(mv.version),
        "alias": assigned_alias,
        "gate_passed": passed,
        "reasons": reasons,
    }


def resolve_champion_version(params: ParamsConfig) -> int:
    """Resolve MLflow @champion alias to an explicit immutable integer MODEL_VERSION."""
    configure_mlflow()
    client = MlflowClient()
    mv = client.get_model_version_by_alias(
        params.serving.model_name,
        params.serving.champion_alias,
    )
    return int(mv.version)


def main() -> None:
    parser = argparse.ArgumentParser(description="Register model or resolve @champion version.")
    parser.add_argument(
        "--resolve-champion",
        action="store_true",
        help="Print only the integer MODEL_VERSION currently assigned to @champion.",
    )
    args = parser.parse_args()
    params = load_params()
    if args.resolve_champion:
        print(resolve_champion_version(params))
    else:
        run_register(params)


if __name__ == "__main__":
    main()
