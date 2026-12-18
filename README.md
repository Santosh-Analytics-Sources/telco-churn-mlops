# `telco-churn-mlops` (v1.1)

End-to-end, production-grade MLOps pipeline for **IBM Telco Customer Churn** prediction — built for clarity, reproducibility, and laptop CPU speed (~15–30s full tuning & training, no GPU required).

> **Frozen Specification:** [telco-churn-mlops-unified-master-spec-v1-1.md](telco-churn-mlops-unified-master-spec-v1-1.md)

---

## Highlights & Governance Contracts

- **Single DVC Owner:** `ingest` stage in `dvc.yaml` owns `data/raw/telco_churn.csv` (no overlapping `data/raw.dvc`).
- **Split Pandera Validation:** `just validate-raw-strict` visibly catches the ~11 whitespace `TotalCharges` rows in the raw IBM CSV; `dvc repro` runs pipeline validation (allowing blanks only when `tenure == 0`) followed by a strict post-clean zero-null Pandera gate.
- **Zero Leakage Guard:** Locked 80/20 stratified holdout split immediately after cleaning; `ColumnTransformer` is fit independently inside every 5-fold CV split; holdout test set is evaluated **once**.
- **OOF Threshold Policy (Anti-Gaming):** No hardcoded `0.50` threshold in `params.yaml`. Operating cutoff is selected strictly on out-of-fold predictions (`target_recall: 0.65`, `min_precision: 0.45`) and persisted with the MLflow model.
- **Shared 9-Feature Contract:** `src/telco_churn/contracts/features.py` enforces exact train-serve parity across training, FastAPI, and Streamlit (with auto-derived `TotalCharges` + optional override).
- **Immutable `MODEL_VERSION` Serving:** CI/CD resolves MLflow `@champion` → an explicit integer `MODEL_VERSION`. FastAPI has **no `GET /train`** and **no silent stub fallback** (`/ready` returns `503` if the pinned model fails to load). Logs safe structured JSON metadata to stdout (`log_raw_features: false`).
- **3-Tier Monitoring:** Evidently AI input data drift (`drift_share=0.30` explicitly on the 9 input columns) + separate prediction drift + delayed-label Recall/PR-AUC performance check.
- **3-Workflow CI / CT / CD:** `ci.yml` (`ruff`, `mypy`, `uv audit`, `pytest`, container smoke, Trivy), `train.yml` (`dvc repro` + CML PR report), `release.yml` (immutable `MODEL_VERSION`, GHCR, Render deploy + live `/ready` smoke test).
- **Explicit Non-Goals (v1.1):** No Kubernetes, no Prometheus/Grafana, no MongoDB Atlas, no Feature Store.

---

## Verified Holdout Results (Untouched 20% Test Split)

| Model | PR-AUC | ROC-AUC | Recall | Precision | F1 | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (`most_frequent`) | 0.2654 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.7346 |
| LogisticRegression (`balanced`) | 0.6406 | 0.8386 | 0.8075 | 0.5025 | 0.6195 | 0.7367 |
| **Optuna LightGBM** (`thr=0.5124`) | **0.6596** | **0.8446** | **0.7540** | **0.5402** | **0.6295** | **0.7644** |

*(Full slice fairness audit across `Contract` and `SeniorCitizen` lives in [docs/MODEL_CARD.md](docs/MODEL_CARD.md).)*

---

## Quickstart

### 1. Install Dependencies (`uv`)
```bash
uv sync
```

### 2. Run the Full DVC Pipeline (Ingest → Validate → Clean → Split → EDA → Tune → Train → Register)
```bash
# Optional camera demo: watch strict Pandera catch the ~11 raw whitespace TotalCharges rows
uv run python -m telco_churn.data.ingest
uv run python -m telco_churn.data.validate --mode strict

# Full reproducible pipeline
uv run dvc repro
```

### 3. Serve Locally (FastAPI + Streamlit UI)
```bash
# Terminal 1 — FastAPI pinned to immutable MODEL_VERSION=1
MODEL_VERSION=1 uv run uvicorn telco_churn.api.app:app --host 0.0.0.0 --port 8000

# Terminal 2 — Streamlit 9-field Risk Gauge & Batch CSV UI
uv run streamlit run app/demo_ui.py --server.port 8501
```
Or run both containers together via Docker Compose:
```bash
docker compose -f docker/docker-compose.yml up --build
```

### 4. Run 3-Tier Drift & Delayed-Label Monitoring
```bash
# Clean baseline (no drift, no Recall alert)
uv run python -m telco_churn.monitoring.simulate_drift --mode clean
uv run python -m telco_churn.monitoring.drift
uv run python -m telco_churn.monitoring.performance

# Simulated 4-feature drift + concept-drift delayed labels (triggers retrain recommendation)
uv run python -m telco_churn.monitoring.simulate_drift --mode drift
uv run python -m telco_churn.monitoring.drift
uv run python -m telco_churn.monitoring.performance
```

### 5. Quality Checks
```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src configs
uv run pytest
```

---

## 6-Episode YouTube Series Map

| Episode | Scope | Key Verification |
| :--- | :--- | :--- |
| **Ep 1 (`ep-01-setup-eda`)** | `uv`, `params.yaml`, Pydantic, 9-feature contract, `ingest`, split `validate`, `clean`, `eda` | Strict Pandera catches real `TotalCharges` blanks; pipeline passes |
| **Ep 2 (`ep-02-dvc-features`)** | DVC DAG, 80/20 `split`, leak-free `ColumnTransformer` | Second `dvc repro` skips unchanged stages; tuning edits skip validation |
| **Ep 3 (`ep-03-optuna-mlflow`)** | Dummy → LogReg → Optuna LightGBM, OOF threshold, SHAP, MLflow `@champion` | Exposes ~73% accuracy trap; promotion gate protects `@champion` |
| **Ep 4 (`ep-04-fastapi-docker`)** | FastAPI (no stub fallback), Streamlit (all 9 fields + batch CSV), Docker Compose | Auto-derived `TotalCharges`; fail-closed `/ready` `503`; `422` batch limits |
| **Ep 5 (`ep-05-cicd-cml`)** | `ci.yml` (`uv audit` + Trivy), `train.yml` (CML), `release.yml` (`MODEL_VERSION`), `render.yaml` | Post-deploy smoke test asserts live `/ready` matches deployed version |
| **Ep 6 (`ep-06-drift-loop`)** | 3-tier Evidently drift (`drift_share=0.30`) + delayed-label performance + `MODEL_CARD.md` | 4-feature shift clears `0.30` threshold; Recall drop flags retrain |

---

## Documentation

- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — System diagram & design trade-offs
- [docs/MODEL_CARD.md](docs/MODEL_CARD.md) — Auto-updated metrics, OOF threshold, and slice fairness audit
- [docs/RUNBOOK.md](docs/RUNBOOK.md) — Rollback procedure, GitHub Environment reviewers, and Render free-tier caveats
- [docs/DEMO_SCRIPT.md](docs/DEMO_SCRIPT.md) — Recording cues & Hinglish voiceover prompts
