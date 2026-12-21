# Episode 6 — Quizzes, Practical Assignments & Solutions (`ep-06-drift-loop`)

Attempt every quiz and hands-on assignment before checking the **Solutions** section!

---

## Part 1: 5-Question Quiz (Self-Check)

1. **Why do we explicitly pass `drift_share=0.30` to `DataDriftPreset` instead of relying on Evidently's default?**
   - A) Evidently crashes without `drift_share`
   - B) Default `drift_share` is `0.50`, so shifting 4 out of 9 features (`44.44%`) would be missed unless we explicitly enforce `params.monitoring.drift_share_threshold` (`0.30`)
   - C) To disable statistical testing

2. **Why is Tier 2 (`predicted_probability` drift) evaluated in a separate report from Tier 1 (the 9 input features)?**
   - A) So mixing output columns into input columns never dilutes the input `drift_share` denominator (`9` features)
   - B) Because Evidently only supports 1 column per report
   - C) To save disk space

3. **What is the key difference between `--mode covariate` and `--mode drift` in `simulate_drift.py`?**
   - A) `--mode covariate` shifts 4 input features (`P(X)`) while keeping original labels intact; `--mode drift` also injects synthetic concept-drift labels (`P(Y|X)`) to test the Tier 3 Recall drop alert
   - B) `--mode covariate` only runs on Linux
   - C) They are identical

4. **What does `performance.py` return if `delayed_labels.parquet` has only 40 rows (`min_samples_for_evaluation: 100`)?**
   - A) It raises a ZeroDivisionError
   - B) `status: "insufficient_samples"`, `alert_triggered: False` (preventing noisy small-sample false alarms)
   - C) It automatically retrains LightGBM

5. **Why does `trigger_retrain.py` support `--create-issue` (human review) before promotion instead of blindly auto-deploying to production?**
   - A) Because GitHub Actions cannot run `dvc repro`
   - B) Because drift can be caused by an upstream data bug rather than real market shift; human-in-the-loop review + CML PR approval keeps production safe
   - C) Because Render does not support API deploys

### Quiz Answer Key
- **1 → B:** Explicit thresholds make drift detection deterministic and testable across library versions.
- **2 → A:** Clean separation of Tier 1 (input features) and Tier 2 (model outputs).
- **3 → A:** Clearly distinguishing covariate shift from synthetic concept drift is scientifically honest and interview-ready.
- **4 → B:** Minimum sample size guards prevent false paging on tiny batches.
- **5 → B:** Governed CT combines automated detection with human oversight before `@champion` changes.

---

## Part 2: 3 Hands-On Practical Assignments

### Assignment 1 — Verify the Exact 4 Drifted Features in `--mode covariate`
**Task:** Run `--mode covariate` followed by `drift.py` in PowerShell, then inspect `reports/monitoring/drift_verdict.json` to confirm which exact 4 features drifted.
- **Hint:** Check `tier_1_data_drift.drifted_features` inside `reports/monitoring/drift_verdict.json`.

### Assignment 2 — Inspect Persistent Monitoring History (`history.jsonl`)
**Task:** Run the clean pipeline + `trigger_retrain.py`, then run the drift pipeline + `trigger_retrain.py`, and inspect `reports/monitoring/history.jsonl`. Verify it contains both a healthy (`should_retrain: false`) and an alert (`should_retrain: true`) JSONL record!
- **Hint:** Use `Get-Content reports\monitoring\history.jsonl` in PowerShell.

### Assignment 3 — Draft 3 Portfolio/Resume Bullets From Your Completed System
**Task:** Using `docs/ARCHITECTURE.md` and `docs/MODEL_CARD.md`, write 3 concise, metrics-backed resume bullet points describing what you built across all 6 episodes.
- **Hint:** Include concrete numbers (`7,043 rows`, `PR-AUC 0.6596`, `Recall 75.4% @ OOF thr=0.5124`, `37 pytest tests`, `3-tier drift_share=0.30`).

---

## Part 3: Solutions (Try First!)

### Solution 1 — Verify Covariate Drift Verdict
```powershell
uv run python -m telco_churn.monitoring.simulate_drift --mode covariate
uv run python -m telco_churn.monitoring.drift
Get-Content reports\monitoring\drift_verdict.json
```
Expected `drifted_features`: `["Contract", "MonthlyCharges", "PaymentMethod", "TotalCharges"]` (`4/9 = 44.44% > 30%`).

### Solution 2 — Verify `history.jsonl` Persistence
```powershell
Remove-Item reports\monitoring\history.jsonl -ErrorAction SilentlyContinue
uv run python -m telco_churn.monitoring.simulate_drift --mode clean
uv run python -m telco_churn.monitoring.drift
uv run python -m telco_churn.monitoring.performance
uv run python -m telco_churn.monitoring.trigger_retrain

uv run python -m telco_churn.monitoring.simulate_drift --mode drift
uv run python -m telco_churn.monitoring.drift
uv run python -m telco_churn.monitoring.performance
uv run python -m telco_churn.monitoring.trigger_retrain

Get-Content reports\monitoring\history.jsonl
```
You will see 2 timestamped JSONL lines: the first with `"should_retrain": false` and the second with `"should_retrain": true` + all 3 alert reasons!

### Solution 3 — Example Portfolio / Resume Bullets
- *Built an end-to-end Telco Customer Churn MLOps pipeline (`uv`, `DVC`, `Pandera`, `Optuna`, `LightGBM`, `MLflow`) with strict 80/20 leakage guards and OOF threshold optimization (`PR-AUC 0.6596`, `Recall 75.4%`, `Precision 54.0%` vs `0%` Dummy baseline recall).*
- *Engineered a fail-closed FastAPI serving layer pinned to immutable MLflow `MODEL_VERSION` artifacts (local SHAP explanations, bounded batch CSV scoring, PII-free `structlog` stdout JSON) alongside a 9-field Streamlit UI and Trivy-hardened non-root multi-stage Docker stack.*
- *Automated 3-workflow GitHub Actions CI/CT/CD (`ruff`, `mypy`, `uv audit`, `37` pytest tests, Trivy, CML PR reports, GHCR SHA deploys to Render) closed by 3-tier Evidently AI data/prediction/delayed-label monitoring and human-in-the-loop retraining alerts.*
