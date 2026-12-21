# Episode 4 — Quizzes, Practical Assignments & Solutions (`ep-04-fastapi-docker`)

Attempt every quiz and hands-on assignment before checking the **Solutions** section!

---

## Part 1: 5-Question Quiz (Self-Check)

1. **When `MODEL_VERSION` is NOT set, what HTTP status codes do `GET /health` and `GET /ready` return?**
   - A) Both return `200`
   - B) `/health` returns `200` (liveness) and `/ready` returns `503` (fail-closed readiness — no silent stub!)
   - C) Both return `404`

2. **Why is there NO `GET /train` endpoint in `src/telco_churn/api/app.py`?**
   - A) FastAPI does not support GET endpoints
   - B) Training belongs in DVC + GitHub Actions CT with human approval, not inside a latency-sensitive inference server
   - C) LightGBM cannot run inside FastAPI

3. **Why is `POST /predict/batch` a sync `def` function using `file.file.read(max_bytes + 1)`?**
   - A) So FastAPI executes CPU-bound pandas/sklearn scoring in its threadpool (not blocking the async event loop) and rejects >10 MB uploads without reading the entire file into RAM
   - B) Because `UploadFile` cannot be used in `async def`
   - C) To disable CSV validation

4. **Why does `src/telco_churn/api/logging.py` emit JSON metadata to `stdout` with `log_raw_features: false`?**
   - A) To protect customer PII and stay compatible with ephemeral container disks (like Render free tier)
   - B) Because Python cannot write files on Windows
   - C) Because `structlog` only supports integers

5. **Why do `docker/Dockerfile.api` and `Dockerfile.ui` switch to `USER appuser` in the runtime stage?**
   - A) To make `uvicorn` faster
   - B) Principle of least privilege: running containers as non-root limits blast radius if the app is ever compromised
   - C) Because Docker requires a user named `appuser`

### Quiz Answer Key
- **1 → B:** Separating liveness (`/health`) from fail-closed readiness (`/ready`) stops load balancers from routing traffic to uninitialized pods.
- **2 → B:** Never mix heavy training jobs with live serving containers.
- **3 → A:** Protects both server responsiveness and memory safety.
- **4 → A:** Safe operational telemetry (`request_id`, `model_version`, `churn_probability`, `risk_band`, `latency_ms`) without PII leaks.
- **5 → B:** Non-root container execution is a core container-security standard.

---

## Part 2: 3 Hands-On Practical Assignments

### Assignment 1 — Prove Extra Fields Return HTTP `422`
**Task:** Add a test in `tests/integration/test_api_contract.py` verifying that sending an extra unknown field (`"gender": "Male"`) to `POST /predict` returns HTTP `422`.
- **Hint:** `CustomerFeatures` has `ConfigDict(extra="forbid")`; reuse `_sample_payload()` and `_ready_predictor()`.

### Assignment 2 — Score a Real 5-Row Batch CSV via PowerShell
**Task:** Export 5 rows from `data/processed/test.parquet` (canonical 9 feature columns) to `sample_batch.csv`, send it to `POST http://127.0.0.1:8000/predict/batch` using `curl.exe`, and inspect the returned `scored_out.csv`.
- **Hint:** Make sure FastAPI is running with `$env:MODEL_VERSION = "1"`.

### Assignment 3 — Test Custom Risk Band Boundaries
**Task:** Call `assign_risk_band()` with custom boundaries `low_max=0.25, medium_max=0.55` in a quick unit test or Python one-liner for probabilities `0.20`, `0.40`, and `0.70`.
- **Hint:** Import `assign_risk_band` from `telco_churn.contracts.prediction`.

---

## Part 3: Solutions (Try First!)

### Solution 1 — Extra-Field `422` Contract Test
Add to `tests/integration/test_api_contract.py`:
```python
def test_predict_rejects_extra_unknown_fields() -> None:
    app = create_app(params=load_params(Path("params.yaml")), predictor=_ready_predictor())
    with TestClient(app) as client:
        resp = client.post("/predict", json={**_sample_payload(), "gender": "Male"})
        assert resp.status_code == 422
```
Run it:
```powershell
uv run pytest tests/integration/test_api_contract.py -k extra_unknown -v
```

### Solution 2 — Score a 5-Row Batch CSV via PowerShell
```powershell
uv run python -c "import pandas as pd; from telco_churn.contracts.features import ALL_FEATURES; pd.read_parquet('data/processed/test.parquet')[list(ALL_FEATURES)].head(5).to_csv('sample_batch.csv', index=False)"
curl.exe -s -X POST http://127.0.0.1:8000/predict/batch -F "file=@sample_batch.csv" -o scored_out.csv
Get-Content scored_out.csv
Remove-Item sample_batch.csv, scored_out.csv
```

### Solution 3 — Custom Risk Band Check
```powershell
uv run python -c "from telco_churn.contracts.prediction import assign_risk_band; print([(p, assign_risk_band(p, 0.25, 0.55)) for p in (0.20, 0.40, 0.70)])"
# Output: [(0.2, 'LOW'), (0.4, 'MEDIUM'), (0.7, 'HIGH')]
```
