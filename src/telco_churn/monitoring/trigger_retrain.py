"""Close the monitoring-to-retraining loop: persist history and optionally dispatch train.yml."""

from __future__ import annotations

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import httpx


def evaluate_monitoring_verdict(
    drift_verdict: dict[str, Any],
    perf_report: dict[str, Any],
) -> dict[str, Any]:
    """Combine Tier 1/2 drift and Tier 3 delayed-label reports into one governed CT verdict."""
    reasons: list[str] = []
    t1 = drift_verdict.get("tier_1_data_drift", {})
    t2 = drift_verdict.get("tier_2_prediction_drift", {})

    # Any triggered tier (input drift, prediction drift, or Recall drop) recommends retraining
    if t1.get("drift_detected"):
        reasons.append(
            f"Tier 1 data drift: {t1.get('drifted_feature_count')}/{t1.get('total_features')} "
            f"features drifted ({t1.get('drifted_feature_share', 0):.1%})"
        )
    if t2.get("drift_detected"):
        reasons.append("Tier 2 prediction probability drift detected")
    if perf_report.get("alert_triggered"):
        reasons.append(
            f"Tier 3 delayed-label Recall drop {perf_report.get('recall_drop')} "
            f"> max {perf_report.get('max_recall_drop')}"
        )

    should_retrain = len(reasons) > 0
    return {
        "timestamp_utc": datetime.now(UTC).isoformat(),
        "should_retrain": should_retrain,
        "reasons": reasons,
        "recommended_action": (
            "Trigger train.yml (CT) for candidate retraining + human approval"
            if should_retrain
            else "No action required — production metrics healthy"
        ),
    }


def dispatch_train_workflow(repo: str, token: str, ref: str = "main") -> int:
    """Trigger .github/workflows/train.yml via GitHub Actions workflow_dispatch API."""
    url = f"https://api.github.com/repos/{repo}/actions/workflows/train.yml/dispatches"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    resp = httpx.post(url, headers=headers, json={"ref": ref}, timeout=15.0)
    resp.raise_for_status()
    return resp.status_code


def create_github_issue(repo: str, token: str, verdict: dict[str, Any]) -> str:
    """Open a human-in-the-loop GitHub Issue summarizing monitoring alerts."""
    url = f"https://api.github.com/repos/{repo}/issues"
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    bullet_lines = "\n".join(f"- {r}" for r in verdict["reasons"])
    body = (
        f"## Automated Monitoring Alert ({verdict['timestamp_utc']})\n\n"
        f"{bullet_lines}\n\n"
        f"**Next step:** Review reports and trigger `train.yml` (`gh workflow run train.yml`)."
    )
    resp = httpx.post(
        url,
        headers=headers,
        json={"title": "[Monitoring Alert] Retraining Recommended", "body": body},
        timeout=15.0,
    )
    resp.raise_for_status()
    return str(resp.json().get("html_url", ""))


def run_trigger(
    monitoring_dir: Path = Path("reports/monitoring"),
    dispatch: bool = False,
    create_issue: bool = False,
) -> dict[str, Any]:
    """Read drift + perf reports, persist monitoring history, and optionally alert/trigger CT."""
    drift_verdict = json.loads((monitoring_dir / "drift_verdict.json").read_text(encoding="utf-8"))
    perf_report = json.loads((monitoring_dir / "perf_report.json").read_text(encoding="utf-8"))
    verdict = evaluate_monitoring_verdict(drift_verdict, perf_report)

    # Append every run as JSONL so teams have an auditable monitoring history over time
    history_path = monitoring_dir / "history.jsonl"
    with history_path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(verdict) + "\n")

    print(f"[ct-loop] should_retrain={verdict['should_retrain']} | reasons={verdict['reasons']}")
    # Dry-run by default; require explicit --create-issue or --dispatch to call GitHub API
    if verdict["should_retrain"] and (dispatch or create_issue):
        repo = os.getenv("GITHUB_REPOSITORY", "")
        token = os.getenv("GITHUB_TOKEN", "")
        if not repo or not token:
            raise RuntimeError(
                "Set GITHUB_REPOSITORY and GITHUB_TOKEN to use --dispatch/--create-issue."
            )
        if create_issue:
            issue_url = create_github_issue(repo=repo, token=token, verdict=verdict)
            print(f"[ct-loop] Opened human-review GitHub Issue: {issue_url}")
        if dispatch:
            status = dispatch_train_workflow(repo=repo, token=token)
            print(f"[ct-loop] Dispatched train.yml for {repo} (HTTP {status}).")
    elif verdict["should_retrain"]:
        print("[ct-loop] Dry-run mode. Use --create-issue or --dispatch to trigger CT.")
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate monitoring reports and trigger CT.")
    parser.add_argument(
        "--create-issue",
        action="store_true",
        help="Open a GitHub Issue for human review when alert triggers.",
    )
    parser.add_argument(
        "--dispatch",
        action="store_true",
        help="Dispatch .github/workflows/train.yml via GitHub API when alert triggers.",
    )
    args = parser.parse_args()
    run_trigger(dispatch=args.dispatch, create_issue=args.create_issue)


if __name__ == "__main__":
    main()
