# TELCO_CHURN_MLOPS_SPEC_v1.1.md — Frozen Master Build Specification

> **Purpose:** Unified, single-source-of-truth specification for **`telco-churn-mlops` (v1.1)**. Consolidates all architectural/governance improvements (immutable version pinning, strict 80/20 leakage guard, OOF threshold policy, 3-tier delayed-label monitoring, safe stdout logging, `uv audit`, 3-workflow CI/CT/CD) and all camera-break fixes (split `validate_raw`/strict demo, single `ingest` DVC owner, 3–4 feature drift with explicit `drift_share`, class weighting + `min_precision` floor, and all 9 UI fields with auto-derived `TotalCharges`).

---

## 1. Project Identity, Scope & Non-Goals

| Field | Value |
| :--- | :--- |
| **Repo Name** | `telco-churn-mlops` |
| **Problem** | Binary classification: predict whether a telecom customer will churn next month (`Churn`: `"Yes"` / `"No"`) |
| **Dataset** | **IBM Telco Customer Churn** (`WA_Fn-UseC_-Telco-Customer-Churn.csv`, \~7,043 rows, 21 columns, \~1 MB) |
| **Audience** | Freshers / beginners watching a creator's **first end-to-end MLOps YouTube video** (6-part series or 1 flagship deep dive) |
| **Compute Profile** | Full tuning & training completes in \~15–30s on standard laptop CPU (no GPU needed) |
| **Explicit Non-Goals (v1.1)** | **No Kubernetes** (`bonus-k8s` Part 2), **no Prometheus/Grafana** (`bonus-observability` Part 2), no MongoDB Atlas, no Feature Store, no `GET /train` endpoint, no JWT auth in v1 |

---

## 2. Core Design Decisions & Bug Fixes (Frozen Rules)

Every item below is a mandatory contract—do not deviate during code generation:

 1. **No `GET /train` inside FastAPI:** Training runs exclusively through DVC and GitHub Actions (`train.yml` + CML) with human-reviewed PR approval.
 2. **Immutable `MODEL_VERSION` Deployment Pinning:**
    * `@champion` and `@challenger` aliases live in the MLflow Model Registry **only** for discovery and promotion tracking.
    * During release/deploy, CI/CD resolves `@champion` → an **explicit integer `MODEL_VERSION`** (e.g., `3`) and injects `MODEL_VERSION` into the container env / Render deploy config.
    * FastAPI loads the exact pinned `models:/<model_name>/<MODEL_VERSION>` artifact (single `sklearn.pipeline.Pipeline` + metadata). **No silent stub fallback in production**—if the approved model fails to load, `/ready` returns `503`.
    * Rollback is simply re-running `release.yml` via `workflow_dispatch` with the previous approved `MODEL_VERSION`.
 3. **Single DVC Ownership for Raw Data:**
    * The `ingest` stage in `dvc.yaml` owns `data/raw/telco_churn.csv` as an `out:`.
    * **Do NOT create `data/raw.dvc`** (DVC rejects overlapping outputs between `.dvc` files and `dvc.yaml` stages). `dvc.lock` tracks the exact MD5 hash and `dvc push` uploads to DagsHub.
 4. **Split Pandera Validation (Camera Demo + Unblocked Pipeline):**
    * `just validate-raw-strict`: Runs strict numeric Pandera schema on untouched `data/raw/telco_churn.csv` so beginners visibly watch Pandera catch the real \~11 `TotalCharges == " "` whitespace rows.
    * `validate` stage inside `dvc.yaml`: Allows blank `TotalCharges` **only when `tenure == 0`**, while still halting on blanks where `tenure > 0`, negative charges, bad categories, or duplicate `customerID`.
    * `clean` stage: Safely coerces `TotalCharges = 0.0` where `tenure == 0`, casts to float, and runs a **strict post-clean Pandera check** (zero nulls allowed).
 5. **Strict 80/20 Holdout & Zero Leakage Guard:**
    * Perform the **80/20 stratified train/test split immediately after `clean`**.
    * **Never touch the 20% holdout test set** during EDA decisions, Optuna tuning, preprocessing fits, or threshold selection.
    * Fit `ColumnTransformer` (imputation + `OneHotEncoder` + scaling) **independently inside every CV fold**.
    * Evaluate `DummyClassifier` (\~73% accuracy trap), `LogisticRegression`, and Optuna-tuned `LightGBM` **once** against the untouched holdout test set.
 6. **Class Weighting + OOF Threshold Policy (Anti-Gaming):**
    * Use class weighting (`class_weight="balanced"` for LogReg; Optuna-tuned `scale_pos_weight` for LightGBM) so `min_recall: 0.65` is genuinely reachable.
    * **Do NOT hardcode a static `classification_threshold: 0.50` in `params.yaml`.** Store the *selection policy* (`target_recall: 0.65`, `min_precision: 0.45`, `fallback_threshold: 0.50`).
    * Fit the threshold strictly on **out-of-fold (OOF) validation predictions** and persist the winning float inside the MLflow model metadata/bundle so FastAPI uses the exact evaluated cutoff.
 7. **Shared Feature Contract (All 9 Features):**
    * `src/telco_churn/contracts/features.py` defines the exact **9** features shared by training, evaluation, FastAPI, and Streamlit:
      * Numeric (3): `tenure`, `MonthlyCharges`, `TotalCharges`
      * Categorical (6): `Contract`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `PaperlessBilling`
    * Streamlit sidebar exposes all 9 fields directly, with `TotalCharges` **auto-derived** as `0.0` when `tenure == 0` else `round(tenure * MonthlyCharges, 2)`, plus an optional *"Override TotalCharges"* input.
 8. **3-Tier Monitoring & Explicit Drift Math:**
    * **Tier 1 — Data Drift (9 input features):** Shift **3–4 correlated features** (e.g., `MonthlyCharges` price hike + `Contract` shift to `Month-to-month` + `PaymentMethod` shift to `Electronic check` + optional `TotalCharges`/`tenure` shift). Pass `drift_share=0.30` **explicitly** to Evidently AI (do not rely on library defaults).
    * **Tier 2 — Prediction Drift:** Track `predicted_probability` distribution separately from the 9 input columns so drift math never gets diluted by mixing inputs and outputs.
    * **Tier 3 — Delayed-Label Performance:** `performance.py` simulates actual churn labels arriving later for \~500 logged predictions, computes `Recall`, `Precision`, `F1`, and `PR-AUC`, and compares against holdout reference metrics.
 9. **Production-Safe Logging (Render Free-Tier Aware):**
    * Never log raw customer feature payloads to disk by default in production.
    * Emit structured JSON operational logs to **stdout** via `structlog` (`timestamp_utc`, `request_id`, `model_version`, `churn_probability`, `risk_band`, `latency_ms`).
    * Local Parquet files are used strictly for the Episode 6 drift simulation.
10. **Fairness & Slice Governance:**
    * Drop `customerID` before modeling. Document exclusion policy for demographic columns (`gender`, `SeniorCitizen`) inside `MODEL_CARD.md`.
    * Run a concise slice audit in `evaluate.py` (Recall & FPR across `Contract` type and `SeniorCitizen` status using the holdout evaluation file) to prove behavior instead of assuming dropping a column equals fairness.

---

## 3. Complete Technology Stack

| Layer | Tool / Library | Notes |
| :--- | :--- | :--- |
| **Packaging & Env** | `uv` + `uv.lock` + `pyproject.toml` (`src`-layout) | Deterministic builds locally and in Docker |
| **Task Runner** | `just` (`justfile`) | Cross-platform shortcuts (Windows PowerShell + Ubuntu CI) |
| **Config & Contracts** | `params.yaml` + **Pydantic v2** | Single source of truth validated in `configs/settings.py` |
| **Data Validation** | **Pandera** | Split `validate_raw` (pipeline) vs. `validate-raw-strict` (camera demo) |
| **EDA** | **Pandas / Plotly** + `nbstripout` | Scripted `reports/eda/eda_report.html` (train split only for target correlations) |
| **Data & Pipeline DAG** | **DVC** (`dvc.yaml`, `dvc.lock`) + **DagsHub** | `ingest` owns raw CSV; no overlapping `data/raw.dvc` |
| **ML & Tuning** | `scikit-learn`, `lightgbm` (pinned), **Optuna** | `ColumnTransformer` + `StratifiedKFold(5)` + TPE sampler + pruner |
| **Tracking, Registry & XAI** | **MLflow** on **DagsHub** + **SHAP** | Nested runs, PR-AUC/Recall/F1/ROC-AUC, SHAP bar plot, `@champion` / `@challenger` |
| **API & UI** | **FastAPI**, Uvicorn, `structlog`, **Streamlit**, `httpx` | Single + batch CSV prediction, JSON stdout logs, no stub fallback |
| **Containers & Security** | Multi-stage non-root `uv` Dockerfiles, **Trivy**, **`uv audit`**, `gitleaks` | Image CVE scan + lockfile dependency scan + secret hygiene |
| **CI / CT / CD** | **GitHub Actions** (3 workflows) + **CML** + **GHCR** + `render.yaml` | `ci.yml`, `train.yml`, `release.yml` (manual `workflow_dispatch` approval gate) |
| **Monitoring** | **Evidently AI** + delayed-label evaluator | Data drift + prediction drift + simulated delayed-label performance |
| **Quality** | `ruff` + `mypy` + `pytest` + `pre-commit` | Unit, contract, Pandera trap, and FastAPI smoke tests |

---

## 4. Target Repository Structure (`src`-Layout)

```text
telco-churn-mlops/
├── .github/workflows/
│   ├── ci.yml                     # ruff, mypy, pytest, uv audit, Docker smoke test, Trivy
│   ├── train.yml                  # CT (dvc repro + CML PR report with metric deltas & plots)
│   └── release.yml                # Resolve/pin MODEL_VERSION, push GHCR, Render deploy + smoke test
├── app/
│   └── demo_ui.py                 # Streamlit UI (Tab 1: 9-field Gauge, Tab 2: Batch CSV)
├── configs/
│   └── settings.py                # Pydantic v2 config & env validator (incl. MODEL_VERSION)
├── data/                          # .gitignore'd; raw CSV owned by DVC ingest stage
│   ├── raw/telco_churn.csv
│   └── processed/                 # telco_clean.parquet, train.parquet, test.parquet
├── docker/
│   ├── Dockerfile.api             # Multi-stage uv build, slim non-root runtime
│   ├── Dockerfile.ui              # Multi-stage uv build, slim non-root Streamlit runtime
│   └── docker-compose.yml         # Local API + UI stack
├── docs/
│   ├── ARCHITECTURE.md            # Diagram + design trade-offs
│   ├── MODEL_CARD.md              # Auto-updated lineage, metrics, slices, fairness, limits
│   ├── RUNBOOK.md                 # Troubleshooting, rollback steps, Render free-tier caveats
│   └── DEMO_SCRIPT.md             # YouTube cues & Hinglish voiceover prompts
├── notebooks/                     # Scratchpad only (outputs stripped by nbstripout)
├── reports/
│   ├── eda/                       # eda_report.html, summary.json
│   ├── evaluation/                # metrics.json, slice_audit.json, confusion_matrix.png, shap.png
│   ├── monitoring/                # reference.parquet, drift_report.html, drift_verdict.json, perf_report.json
│   └── best_params.json           # Winning Optuna hyperparameters + fitted OOF threshold
├── src/telco_churn/
│   ├── __init__.py
│   ├── contracts/
│   │   ├── features.py            # Canonical 9-feature contract shared by train & serve
│   │   └── prediction.py          # Request/Response schemas, risk bands, batch limits
│   ├── data/
│   │   ├── ingest.py              # Download/verify raw CSV (sole DVC owner)
│   │   ├── validate.py            # Split validate_raw (pipeline) & validate-raw-strict (demo)
│   │   ├── clean.py               # Coerce TotalCharges blanks (tenure==0 -> 0.0) + strict check
│   │   ├── split.py               # Stratified 80/20 holdout split (locked before tuning)
│   │   └── eda.py                 # Reproducible HTML/JSON EDA on train split
│   ├── features/
│   │   └── build_pipeline.py      # ColumnTransformer builder (fitted strictly per CV fold)
│   ├── models/
│   │   ├── threshold.py           # OOF threshold selector (target_recall + min_precision)
│   │   ├── evaluate.py            # Centralized metrics, holdout eval, slice fairness audit
│   │   ├── tune.py                # Optuna TPE + class weighting + nested MLflow runs
│   │   ├── train.py               # Dummy -> LogReg -> tuned LightGBM + SHAP + ref Parquet
│   │   └── register.py            # Promotion gate, @champion/@challenger, MODEL_CARD update
│   ├── monitoring/
│   │   ├── drift.py               # Tier 1 (input data drift) & Tier 2 (prediction drift)
│   │   ├── performance.py         # Tier 3 (delayed-label Recall/Precision/F1/PR-AUC check)
│   │   └── simulate_drift.py      # Injects 3-4 feature shift + synthetic delayed labels
│   └── api/
│       ├── app.py                 # FastAPI (/health, /ready, /predict, /predict/batch)
│       ├── predictor.py           # Loads exact pinned MODEL_VERSION pipeline (no stub fallback)
│       └── logging.py             # Safe structlog stdout JSON logger (no raw PII payloads)
├── tests/
│   ├── unit/                      # Config, Pandera trap, cleaning, threshold, risk bands
│   ├── contract/                  # Train-serve 9-feature parity & batch limit errors
│   └── integration/               # 1-batch training smoke test + FastAPI httpx contract tests
├── dvc.yaml                       # Stage DAG (ingest owns raw CSV)
├── params.yaml                    # Single source of truth
├── render.yaml                    # Render Blueprint for API + UI (free-tier documented)
├── pyproject.toml                 # uv project metadata, ruff, mypy, pytest config
├── uv.lock
├── .pre-commit-config.yaml        # ruff, nbstripout, gitleaks
├── .dockerignore
├── .env.example
└── justfile
```

---

## 5. Frozen `params.yaml` Contract

```yaml
data:
  raw_path: data/raw/telco_churn.csv
  processed_dir: data/processed
  target_col: Churn
  positive_label: "Yes"
  drop_cols: [customerID]          # Demographics excluded from model, audited in slice check
  audit_cols: [SeniorCitizen]      # Retained in holdout audit file for slice evaluation only

features:
  numeric_cols: [tenure, MonthlyCharges, TotalCharges]
  categorical_cols:
    - Contract
    - InternetService
    - OnlineSecurity
    - TechSupport
    - PaymentMethod
    - PaperlessBilling

split:
  test_size: 0.20                  # Locked untouched holdout before tuning
  n_splits: 5                      # StratifiedKFold inside training split only
  seed: 42

tuning:
  n_trials: 25                     # Fast CPU runtime (~15-30s)
  timeout_sec: 180
  sampler_seed: 42
  model_family: lightgbm           # dummy | logreg | lightgbm
  use_class_weights: true          # balanced (LogReg) / tuned scale_pos_weight (LightGBM)

evaluation:
  primary_metric: average_precision
  threshold_strategy: target_recall
  target_recall: 0.65
  min_precision: 0.45              # Prevents degenerate low thresholds predicting all churn
  fallback_threshold: 0.50         # Used only if no OOF cutoff meets policy
  risk_bands:
    low_max: 0.30
    medium_max: 0.60

promotion:
  min_pr_auc: 0.63
  min_recall: 0.65
  min_precision: 0.45
  min_improvement: 0.005           # Must beat current @champion PR-AUC

serving:
  model_name: telco-churn-classifier
  champion_alias: champion         # Used by CI/CD to resolve immutable MODEL_VERSION
  fail_on_model_load_error: true   # /ready returns 503 if pinned version fails to load
  max_batch_rows: 5000
  max_upload_mb: 10

monitoring:
  drift_share_threshold: 0.30      # Explicitly passed to Evidently DataDriftPreset(drift_share=...)
  prediction_drift_enabled: true
  performance_monitoring_enabled: true
  min_samples_for_evaluation: 100
  max_recall_drop: 0.08            # Delayed-label alert threshold vs holdout Recall

logging:
  log_raw_features: false          # Production safety: metadata only to stdout
  log_predictions: true
  log_model_version: true
```

---

## 6. DVC Pipeline DAG (`dvc.yaml`)

Explicit `params:` keys per stage guarantee editing `tuning.n_trials` never reruns ingestion, validation, cleaning, or EDA:

| Stage | Command | Key Deps / Params | Outputs / Metrics |
| :--- | :--- | :--- | :--- |
| `ingest` | `uv run python -m telco_churn.data.ingest` | — | `data/raw/telco_churn.csv` (**sole owner**) |
| `validate` | `uv run python -m telco_churn.data.validate --mode pipeline` | `data/raw`, `validate.py`, `params: [data, features]` | pass/fail (allows blank `TotalCharges` only if `tenure == 0`) |
| `clean` | `uv run python -m telco_churn.data.clean` | `data/raw`, `clean.py`, `params: [data, features]` | `data/processed/telco_clean.parquet` (post-clean strict gate) |
| `split` | `uv run python -m telco_churn.data.split` | `telco_clean.parquet`, `split.py`, `params: [data, split]` | `data/processed/train.parquet`, `data/processed/test.parquet` |
| `eda` | `uv run python -m telco_churn.data.eda` | `train.parquet`, `eda.py` | `reports/eda/` (`cache: false`) |
| `tune` | `uv run python -m telco_churn.models.tune` | `train.parquet`, `tune.py`, `params: [features, split, tuning, evaluation]` | `reports/best_params.json` (includes fitted OOF threshold) |
| `train_eval` | `uv run python -m telco_churn.models.train` | `train.parquet`, `test.parquet`, `best_params.json`, `train.py` | `reports/evaluation/metrics.json` (`cache: false`), `slice_audit.json`, SHAP plot, `reports/monitoring/reference.parquet` |
| `register` | `uv run python -m telco_churn.models.register` | `metrics.json`, `register.py`, `params: [promotion, serving]` | MLflow `@champion` / `@challenger`, updated `docs/MODEL_CARD.md` |

---

## 7. API, UI & Monitoring Contracts

### FastAPI Endpoints (`src/telco_churn/api/app.py`)

* `GET /health` → `{"status": "ok"}` (liveness probe)
* `GET /ready` → `{"status": "ready", "model_version": "<int>", "threshold": <float>}` (`503` if pinned version failed to load)
* `POST /predict` → validates all **9** fields via `contracts/features.py`; returns `churn_probability`, `predicted_churn` (using artifact's persisted threshold), `risk_band` (`LOW` / `MEDIUM` / `HIGH`), `model_version`, `top_drivers`, `request_id`, `timestamp_utc`.
* `POST /predict/batch` → CSV upload enforcing `max_upload_mb` (10 MB) and `max_batch_rows` (5,000 rows); validates required 9 columns; returns scored CSV or crisp `422` error.
* Logs only metadata (`request_id`, `model_version`, `churn_probability`, `risk_band`, `latency_ms`) to **stdout** JSON.

### Streamlit UI (`app/demo_ui.py`)

* **Tab 1 — Single Customer Risk Gauge:** Sidebar exposes all **9** fields (`Contract`, `tenure`, `MonthlyCharges`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `PaperlessBilling`, and auto-derived `TotalCharges` with optional manual override) → Plotly gauge (`0–100%`) + risk band + top driver bars + raw JSON expander.
* **Tab 2 — Batch CSV Scoring:** Upload CSV → calls `POST /predict/batch` → KPI summary + preview table + download scored CSV.

### 3-Tier Drift & Delayed-Label Monitoring

* `simulate_drift.py --mode clean` vs `--mode drift`:
  * Shifts **4 correlated features** (`MonthlyCharges`, `Contract`, `PaymentMethod`, `TotalCharges`) so drift unambiguously clears `drift_share_threshold: 0.30` on the 9-column input set.
  * Passes `drift_share=0.30` explicitly to Evidently `DataDriftPreset`.
* `drift.py`: Generates **Tier 1 (Data Drift)** and **Tier 2 (Prediction Drift)** reports (`drift_report.html` + `drift_verdict.json`).
* `performance.py`: Generates **Tier 3 (Delayed-Label Performance)** report (`perf_report.json`) simulating actual churn labels arriving for \~500 predictions and flagging if `Recall` drops by more than `max_recall_drop: 0.08`.

---

## 8. 3-Workflow CI / CT / CD & Security

Use least-privilege `permissions:` in every workflow and pin GitHub Action versions (SHA or exact major/minor tag).

1. **`ci.yml` (every PR & push):**
   * `uv sync --frozen` → `ruff check .` → `ruff format --check .` → `mypy src`
   * `uv audit` (dependency vulnerability scan against OSV)
   * `pytest` (unit + contract + Pandera trap + FastAPI `httpx` smoke tests)
   * Build `docker/Dockerfile.api`, run container, verify `/health` and `/ready` + sample `/predict`
   * **Trivy** container image CVE scan
2. **`train.yml` (CT — `workflow_dispatch`, schedule, or PR changing `params.yaml` / `data/` / `src/telco_churn/models/`):**
   * `dvc pull` (with `DAGSHUB_TOKEN`) → `dvc repro` → `dvc metrics diff main`
   * **CML** comments on PR with metric delta table (Dummy vs LogReg vs LightGBM), fitted OOF threshold, confusion matrix, SHAP plot, and gate pass/fail status
3. **`release.yml` (CD — manual `workflow_dispatch` taking explicit `model_version` input, or push to `main`/tag):**
   * Resolves exact integer `MODEL_VERSION` (from input or `@champion` lookup) and records it in deployment metadata
   * Builds & pushes `ghcr.io/<owner>/telco-churn-api:<sha>` (+ `:<model_version>`) and UI image
   * Triggers Render deploy webhooks (`render.yaml` Blueprint)
   * Runs **post-deployment smoke test** against live Render `/health`, `/ready` (asserting deployed `model_version` matches!), and one sample `/predict` call.

*(Note: Document in `docs/RUNBOOK.md` that GitHub Environment "Required Reviewers" work free on public repos, and that Render free services spin down after 15 min idle with \~1 min cold start and share 750 free instance hours/month per workspace.)*

---

## 9. YouTube Series Branches & Acceptance Criteria

| Branch / Tag | Scope | Camera Acceptance Test |
| :--- | :--- | :--- |
| `ep-01-setup-eda` (`v0.1-ep01`) | `uv`, `params.yaml`, Pydantic, `contracts/features.py`, `ingest`, split `validate`, `clean`, `eda` | `just validate-raw-strict` fails visibly on real `TotalCharges` blanks; `dvc repro` passes `validate` + `clean` |
| `ep-02-dvc-features` (`v0.2-ep02`) | DagsHub DVC, `split.py`, `ColumnTransformer`, `dvc.yaml` | Second `dvc repro` skips unchanged stages; changing `tuning.n_trials` skips data validation |
| `ep-03-optuna-mlflow` (`v0.3-ep03`) | Dummy → LogReg → Optuna LightGBM, OOF threshold, SHAP, `@champion` gate | Exposes \~73% accuracy trap; test set untouched during tuning; failed gate keeps `@champion` safe |
| `ep-04-fastapi-docker` (`v0.4-ep04`) | FastAPI (no stub fallback), Streamlit (all 9 fields + batch CSV), Docker Compose | Auto-derived `TotalCharges` updates smoothly; invalid input returns clean `422`; batch limits enforced |
| `ep-05-cicd-cml` (`v0.5-ep05`) | `ci.yml`, `train.yml` + CML, `release.yml` + `MODEL_VERSION`, `render.yaml` | `uv audit` + Trivy pass; CML posts PR table; deploy smoke test verifies exact `model_version` |
| `ep-06-drift-loop` (`v0.6-ep06`) | 3-tier monitoring (`drift.py`, `performance.py`, `simulate_drift.py`), `MODEL_CARD.md` | 4-feature drift clears `0.30` threshold; delayed-label report flags Recall drop & proposes retrain |

---

