# Experimental Jupyter Notebooks (`notebooks/`)

These **6 phase-by-phase experimental notebooks** mirror the exact 6-episode YouTube teaching flow:

> **Experiment & Explore in a Notebook (`.ipynb`) → Refactor & Harden into Production (`src/telco_churn/*.py`)**

Outputs are intentionally stripped (enforced by `nbstripout` in `.pre-commit-config.yaml`) so Git diffs stay clean.

## Lifecycle Map

| Phase | Notebook | Production Refactor Target |
| :--- | :--- | :--- |
| **Phase 1 (Ep 1)** | `01_data_exploration_and_validation.ipynb` | `src/telco_churn/data/{ingest,validate,clean,split,eda}.py` |
| **Phase 2 (Ep 2)** | `02_feature_engineering_and_leakage_lab.ipynb` | `src/telco_churn/features/build_pipeline.py` & `dvc.yaml` |
| **Phase 3 (Ep 3)** | `03_modeling_tuning_threshold_and_shap.ipynb` | `src/telco_churn/models/{tune,threshold,evaluate,train,register}.py` |
| **Phase 4 (Ep 4)** | `04_inference_contract_and_local_shap.ipynb` | `src/telco_churn/contracts/*.py`, `api/{app,predictor,logging}.py`, `app/demo_ui.py` |
| **Phase 5 (Ep 5)** | `05_cicd_gate_and_release_simulation.ipynb` | `models/register.py`, `.github/workflows/{ci,train,release}.yml`, `render.yaml` |
| **Phase 6 (Ep 6)** | `06_drift_and_delayed_label_monitoring.ipynb` | `src/telco_churn/monitoring/{simulate_drift,drift,performance,trigger_retrain}.py` |

## Running Locally on Windows 11 (Zero Extra Bloat in `uv.lock`)

```powershell
# Launch JupyterLab using uv's ephemeral --with flag (uses the project's .venv!)
uv run --with jupyterlab jupyter lab notebooks/
```

Or open any `.ipynb` file directly in **VS Code** and select the project's `.venv` Python kernel.
