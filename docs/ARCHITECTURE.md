# System Architecture — `telco-churn-mlops` (v1.1)

## End-to-End MLOps Architecture

```mermaid
flowchart LR
    Raw["IBM Telco CSV\n(sole DVC owner: ingest)"] --> Val["Pandera Validate\n(split strict vs pipeline)"]
    Val --> Clean["Clean + Post-Clean\nStrict Pandera Gate"]
    Clean --> Split["Locked 80/20\nStratified Holdout"]
    Split -->|80% Train| EDA["Train-Only EDA"]
    Split -->|80% Train| Tune["Optuna TPE + 5-Fold CV\n+ OOF Threshold Policy"]
    Tune --> Train["Train & Eval Once on\n20% Holdout + SHAP"]
    Split -->|20% Holdout| Train
    Train --> Reg["MLflow Registry\nPromotion Gate (@champion)"]
    Reg -->|"Resolve @champion ->\nImmutable MODEL_VERSION"| CD["GitHub Actions CD\nGHCR + Render Deploy"]
    CD --> API["FastAPI\n(No stub fallback,\nJSON stdout logs)"]
    API --> UI["Streamlit UI\n(All 9 fields + Batch CSV)"]
    Train --> Ref["reference.parquet"]
    Ref --> Mon["3-Tier Monitoring\nData + Pred + Delayed-Label"]
    Mon -.->|"Drift / Recall Drop Alert"| CT["GitHub Actions CT\ndvc repro + CML PR"]
```

## Key Design Decisions & Trade-Offs

| Decision | Choice in v1.1 | Why |
| :--- | :--- | :--- |
| **Raw Data Ownership** | `ingest` stage in `dvc.yaml` (no `data/raw.dvc`) | Prevents DVC overlapping output conflicts while tracking exact MD5 in `dvc.lock`. |
| **Leakage Prevention** | Immediate 80/20 split after `clean`; `ColumnTransformer` fit inside every CV fold | Guarantees EDA, Optuna tuning, imputation/scaling, and threshold selection never peek at the 20% holdout. |
| **Threshold Policy** | OOF-fitted threshold (`target_recall: 0.65`, `min_precision: 0.45`) | Prevents both static 0.50 myopia and degenerate low thresholds that predict everyone as churn. |
| **Deployment Pinning** | Resolve `@champion` → integer `MODEL_VERSION`; fail-closed `/ready` (`503`) | Ensures reproducible deployments, zero silent stub predictions, and one-click rollback via `workflow_dispatch`. |
| **Production Logging** | Structured JSON metadata to stdout (`structlog`, `log_raw_features: false`) | Safe on ephemeral Render free-tier disks and avoids writing raw customer PII to local files. |
| **Monitoring** | 3-tier Evidently (`drift_share=0.30` on 9 inputs + separate prediction drift + delayed-label Recall drop) | Avoids diluting input drift with prediction columns and catches concept drift when actual labels arrive. |
| **Explicit Non-Goals** | No Kubernetes, no Prometheus/Grafana, no MongoDB Atlas, no `GET /train` | Keeps the entire stack laptop-friendly (full pipeline ~1 min on CPU) and beginner-readable for a first end-to-end MLOps build. |
