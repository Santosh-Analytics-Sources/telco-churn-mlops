# Operations Runbook — `telco-churn-mlops`

## 1. Immutable `MODEL_VERSION` Deployment & Rollback

- `@champion` and `@challenger` aliases live in the MLflow Model Registry **only** for discovery and promotion governance.
- Production serving **never** loads a mutable alias directly and **never** falls back to a stub model.
- During CD (`.github/workflows/release.yml`), CI resolves `@champion` → an explicit integer `MODEL_VERSION` (e.g., `1`, `2`, `3`), updates Render's `MODEL_VERSION` env var via Render API (when `RENDER_API_KEY` + `RENDER_API_SERVICE_ID` secrets are configured), builds/pushes tagged GHCR images, triggers Render deploy webhooks, and verifies `/ready` reports the exact expected `model_version`.

### Fast Rollback Procedure
1. Open **GitHub → Actions → `CD — Immutable MODEL_VERSION Release & Render Deploy`**.
2. Click **Run workflow** (`workflow_dispatch`).
3. Enter the previous known-good integer in `model_version` (e.g., `1`).
4. Confirm the post-deployment smoke test passes on `/health`, `/ready` (matching the rolled-back `model_version`), and `/predict`.

### Configuring the DagsHub DVC Remote
```bash
uv run dvc remote add -d origin https://dagshub.com/<your-user>/telco-churn-mlops.dvc
uv run dvc remote modify origin --local auth basic
uv run dvc remote modify origin --local user <your-user>
uv run dvc remote modify origin --local password <your-dagshub-token>
uv run dvc push
```

---

## 2. GitHub Environment Approval Gate

- `release.yml` targets `environment: production`.
- Configure **Required Reviewers** under **Repository Settings → Environments → `production`** so a human approves every production deployment.
- **Note:** GitHub Environment protection rules ("Required Reviewers") are **free on public repositories** (GitHub Pro/Team/Enterprise is required on private repos).

---

## 3. Render Free-Tier Caveats

- **Idle spin-down:** Render free web services spin down after **15 minutes** of inactivity.
- **Cold start:** The first request after spin-down takes **~45–60 seconds** while the container boots and loads the pinned MLflow pipeline (`release.yml` smoke test retries up to 90s).
- **Monthly quota:** Render workspaces share **750 free instance hours/month** across all free services (running 2 free services 24/7 would exceed 750h, so idle spin-down keeps demo stacks comfortably within free tier).
- **Ephemeral disk:** Free Render instances have ephemeral local filesystems. That is why FastAPI logs operational metadata strictly to **stdout JSON** (`log_raw_features: false`) and never writes raw customer payloads to disk.

---

## 4. Troubleshooting

| Symptom | Likely Cause | Fix |
| :--- | :--- | :--- |
| `GET /ready` returns `503` | `MODEL_VERSION` env var unset, or MLflow credentials invalid | Verify `MODEL_VERSION`, `MLFLOW_TRACKING_URI`, and DagsHub token in Render/Docker env. |
| `POST /predict` returns `422` | Missing/extra field or invalid category string | Check request matches the canonical 9 features in `src/telco_churn/contracts/features.py`. |
| `POST /predict/batch` returns `422` | File > 10 MB, > 5,000 rows, or missing required columns | Split CSV under limits and verify all 9 feature headers are present. |
| `dvc pull` fails in CI | Missing `DAGSHUB_TOKEN` secret | Add `DAGSHUB_USER` and `DAGSHUB_TOKEN` to GitHub Repository Secrets. |
