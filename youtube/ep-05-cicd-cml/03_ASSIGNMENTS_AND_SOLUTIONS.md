# Episode 5 — Quizzes, Practical Assignments & Solutions (`ep-05-cicd-cml`)

Attempt every quiz and hands-on assignment before checking the **Solutions** section!

---

## Part 1: 5-Question Quiz (Self-Check)

1. **Why does `train.yml` run `uv run dvc repro train_eval` on Pull Requests instead of full `dvc repro`?**
   - A) Because `register` does not work on Linux
   - B) To prevent unreviewed PRs from running `register` and mutating the production `@champion` alias before human review
   - C) To skip `tune`

2. **Why is `--ignore-until-fixed` preferred over `--ignore` in `uv audit`?**
   - A) It disables vulnerability checks permanently
   - B) It ignores an unfixed upstream advisory only while no fix exists, and automatically fails CI once a patched version ships
   - C) It speeds up `pytest`

3. **Why does `render.yaml` set `healthCheckPath: /ready` instead of `/health` for `telco-churn-api`?**
   - A) `/health` is deprecated
   - B) `/health` returns `200` even if the pinned model failed to load; `/ready` returns `503` so Render never routes traffic to a broken instance
   - C) Render requires `/ready` on all web services

4. **Why does `render.yaml` use `runtime: image` (pointing to GHCR) rather than `runtime: docker`?**
   - A) So Render deploys the exact immutable SHA image built and Trivy-scanned in CI ("build once, deploy the exact artifact") instead of rebuilding a different image from source
   - B) Because Render does not support Dockerfiles
   - C) Because `runtime: image` disables environment variables

5. **How do you roll back production from `v2` to `v1` in `telco-churn-mlops`?**
   - A) SSH into the Render container and edit `mlflow.db`
   - B) Trigger `release.yml` via `workflow_dispatch` with explicit input `model_version: 1` and verify the post-deploy `/ready` smoke test asserts `model_version == "1"`
   - C) Delete the GitHub repository

### Quiz Answer Key
- **1 → B:** Keeps `@champion` protected during unreviewed PR experimentation.
- **2 → B:** Prevents forgotten permanent security ignores.
- **3 → B:** Guarantees fail-closed readiness routing on Render.
- **4 → A:** Enforces artifact immutability between CI security scanning and production serving.
- **5 → B:** Fast, auditable, repeatable rollback with automated post-deploy verification.

---

## Part 2: 3 Hands-On Practical Assignments

### Assignment 1 — Add a Trivy Severity Contract Test
**Task:** Add an assertion in `tests/unit/test_workflows_and_release.py` verifying that `.github/workflows/ci.yml` configures Trivy with `severity: CRITICAL,HIGH` and `exit-code: "1"`.
- **Hint:** Look at `test_ci_workflow_enforces_quality_uv_audit_and_trivy()`.

### Assignment 2 — Configure Production Environment Reviewers on Your Fork
**Task:** In your GitHub repo **Settings → Environments**, create an environment named `production`, add yourself under **Required reviewers**, and verify that `.env.example` lists all required Render & DagsHub secrets.
- **Hint:** GitHub Environment protection rules are free on public repositories!

### Assignment 3 — Test the Immutable Champion Resolver Locally
**Task:** Run `uv run python -m telco_churn.models.register --resolve-champion` in PowerShell and verify it outputs a clean integer string (`1`) suitable for `GITHUB_OUTPUT`.
- **Hint:** Ensure Episode 3 (`dvc repro`) has registered `v1 -> @champion` in local `mlflow.db`.

---

## Part 3: Solutions (Try First!)

### Solution 1 — Trivy Severity Contract Assertion
Update `test_ci_workflow_enforces_quality_uv_audit_and_trivy()` in `tests/unit/test_workflows_and_release.py`:
```python
    assert "aquasecurity/trivy-action@" in text
    assert "severity: CRITICAL,HIGH" in text
    assert 'exit-code: "1"' in text
```
Run it:
```powershell
uv run pytest tests/unit/test_workflows_and_release.py -v
```

### Solution 2 — GitHub Secrets & Environment Checklist
Under **Repository Settings → Secrets and variables → Actions**:
- **Secrets:** `MLFLOW_TRACKING_URI`, `DAGSHUB_USER`, `DAGSHUB_TOKEN`, `RENDER_API_KEY`, `RENDER_API_SERVICE_ID`, `RENDER_API_DEPLOY_HOOK`, `RENDER_UI_DEPLOY_HOOK`
- **Variables:** `RENDER_API_URL` (e.g., `https://telco-churn-api.onrender.com`)
- **Environment (`production`):** Enable **Required reviewers** and add your GitHub username.

### Solution 3 — Champion Resolver Verification
```powershell
$ver = uv run python -m telco_churn.models.register --resolve-champion
Write-Output "Resolved MODEL_VERSION=$ver"
# Expected: Resolved MODEL_VERSION=1
```
