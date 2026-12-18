# YouTube Recording & Demo Script — `telco-churn-mlops`

Concise camera cues and Hinglish voiceover prompts aligned with the 6-episode series acceptance tests.

## Episode 1 — Setup, Contracts, Split Pandera & Train-Only EDA (`ep-01-setup-eda`)
- **Cue 1:** Run `just ingest` → show `7,043 rows x 21 cols` downloaded cleanly (no `data/raw.dvc`).
- **Cue 2 (Camera Trap):** Run `just validate-raw-strict` → watch Pandera fail visibly on the real `TotalCharges == " "` whitespace rows.
  - *Voiceover:* *"Dekho, real-world data mein blank spaces aate hain — Pandera ne training start hone se pehle hi 11 corrupt rows pakad liye!"*
- **Cue 3:** Run `just validate` → `just clean` → `just split` → `just eda` → open `reports/eda/eda_report.html` (strictly train split).

## Episode 2 — DVC DAG & Leak-Free Feature Pipeline (`ep-02-dvc-features`)
- **Cue 1:** Run `just dvc-dag` and `just repro` twice → second run skips every stage (`Data and pipelines are up to date.`).
- **Cue 2:** Bump `tuning.n_trials` in `params.yaml` → run `just dvc-status` → prove data validation and cleaning are untouched.
  - *Voiceover:* *"Sirf hyperparameter change kiya, toh DVC ne data validation aur cleaning dobara nahi chalaya — zero wasted compute!"*

## Episode 3 — Optuna, OOF Threshold, SHAP & MLflow `@champion` (`ep-03-optuna-mlflow`)
- **Cue 1:** Run `just repro` → highlight `DummyClassifier` **73.46% accuracy / 0% recall** trap vs Optuna LightGBM (`PR-AUC ~0.66`, `Recall ~0.75`, `Precision ~0.54` at OOF threshold).
- **Cue 2:** Show `reports/evaluation/shap.png` and auto-generated `docs/MODEL_CARD.md` (including `Contract` and `SeniorCitizen` slice audit).
- **Cue 3:** Point out `@champion` promotion gate protecting production if a weak candidate fails.

## Episode 4 — FastAPI, Streamlit (9 Fields) & Docker (`ep-04-fastapi-docker`)
- **Cue 1:** Start API without `MODEL_VERSION` → hit `GET /ready` → show fail-closed `503` (no silent stub!).
- **Cue 2:** Set `MODEL_VERSION=1` → hit `GET /ready` (`200`), `POST /predict` (show JSON stdout log without raw PII), and `POST /predict/batch`.
- **Cue 3:** Open Streamlit UI → move `tenure` slider to show auto-derived `TotalCharges`, score single customer gauge + SHAP bars, and upload a batch CSV.

## Episode 5 — 3-Workflow CI / CT / CD, Security & Render (`ep-05-cicd-cml`)
- **Cue 1:** Walk through `ci.yml` (`ruff`, `mypy`, `uv audit`, `pytest`, container smoke, Trivy), `train.yml` (`dvc repro` + CML PR comment), and `release.yml` (`--resolve-champion` → GHCR → Render smoke test).
- **Cue 2:** Explain one-click rollback by re-running `release.yml` with previous integer `model_version`.

## Episode 6 — 3-Tier Evidently Drift & Delayed-Label Loop (`ep-06-drift-loop`)
- **Cue 1:** Run `just simulate-clean`, `just monitor-drift`, `just monitor-perf` → all green (`retrain_recommended: false`).
- **Cue 2:** Run `just simulate-drift` (4 correlated features shifted + concept drift delayed labels) → `just monitor-drift` → `just monitor-perf`.
- **Cue 3:** Open `reports/monitoring/drift_report.html`, `drift_verdict.json` (`drift_share=0.30` cleared!), and `perf_report.json` (Recall drop > `0.08` triggers retrain proposal).
  - *Voiceover:* *"Deployment end nahi hota — data drift, prediction drift, aur delayed labels teenon pakad ke hum continuous training loop close karte hain!"*
