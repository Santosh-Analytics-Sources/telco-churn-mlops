set windows-shell := ["powershell.exe", "-NoLogo", "-Command"]

# Sync locked dependencies
sync:
    uv sync

# Episode 1: Raw data ingestion (sole DVC owner)
ingest:
    uv run python -m telco_churn.data.ingest

# Camera demo: strict Pandera schema visibly catches the ~11 blank TotalCharges rows
validate-raw-strict:
    uv run python -m telco_churn.data.validate --mode strict

# Pipeline validation: allows blank TotalCharges ONLY when tenure == 0
validate:
    uv run python -m telco_churn.data.validate --mode pipeline

# Clean raw CSV -> telco_clean.parquet (with post-clean strict Pandera gate)
clean:
    uv run python -m telco_churn.data.clean

# Locked 80/20 stratified holdout split
split:
    uv run python -m telco_churn.data.split

# Reproducible EDA report on train split only (zero test leakage)
eda:
    uv run python -m telco_churn.data.eda

# Episode 3: Optuna tuning, holdout training/eval, and MLflow registry promotion
tune:
    uv run python -m telco_churn.models.tune

train:
    uv run python -m telco_churn.models.train

register:
    uv run python -m telco_churn.models.register

# Episode 4: FastAPI, Streamlit UI, and Docker Compose
api:
    uv run uvicorn telco_churn.api.app:app --host 0.0.0.0 --port 8000 --reload

ui:
    uv run streamlit run app/demo_ui.py --server.port 8501

docker-up:
    docker compose -f docker/docker-compose.yml up --build

docker-down:
    docker compose -f docker/docker-compose.yml down

# Episode 6: 3-tier Evidently drift & delayed-label performance monitoring
simulate-clean:
    uv run python -m telco_churn.monitoring.simulate_drift --mode clean

simulate-drift:
    uv run python -m telco_churn.monitoring.simulate_drift --mode drift

monitor-drift:
    uv run python -m telco_churn.monitoring.drift

monitor-perf:
    uv run python -m telco_churn.monitoring.performance

trigger-retrain:
    uv run python -m telco_churn.monitoring.trigger_retrain

monitor-all: simulate-drift monitor-drift monitor-perf trigger-retrain

# Run full DVC pipeline
repro:
    uv run dvc repro

# Inspect DVC DAG and cache status
dvc-dag:
    uv run dvc dag

dvc-status:
    uv run dvc status

# Push/pull DVC-tracked data to/from DagsHub remote
dvc-push:
    uv run dvc push

dvc-pull:
    uv run dvc pull

# Quality checks
lint:
    uv run ruff check .
    uv run ruff format --check .

typecheck:
    uv run mypy src configs

test:
    uv run pytest

check: lint typecheck test
