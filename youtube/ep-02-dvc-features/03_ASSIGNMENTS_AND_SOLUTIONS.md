# Episode 2 — Quizzes, Practical Assignments & Solutions (`ep-02-dvc-features`)

Attempt every quiz and hands-on challenge before checking the **Solutions** section below!

---

## Part 1: 5-Question Quiz (Self-Check)

1. **What is the difference between `dvc.yaml` and `dvc.lock`?**
   - A) `dvc.yaml` stores raw CSV data; `dvc.lock` stores model weights
   - B) `dvc.yaml` declares pipeline stages, dependencies, and params; `dvc.lock` records exact MD5 hashes and parameter values for reproducibility
   - C) They are identical backup copies

2. **When you change `tuning.n_trials` from `25` to `30` in `params.yaml`, why does `dvc repro` skip `validate` and `clean`?**
   - A) DVC ignores `params.yaml` changes
   - B) Only `tune` (and `train_eval`) declare `tuning` in their `params:` list in `dvc.yaml`; `validate` and `clean` only track `[data, features]`
   - C) Because `validate` has no outputs

3. **Why do we set `remainder="drop"` on our `ColumnTransformer` in `src/telco_churn/features/build_pipeline.py`?**
   - A) To drop rows with missing values
   - B) To guarantee non-feature columns like `SeniorCitizen` (retained in `test.parquet` strictly for fairness slice audits) never leak into model training
   - C) To speed up `StandardScaler`

4. **Why is `OneHotEncoder(handle_unknown="ignore")` essential for production serving?**
   - A) It automatically deletes unseen categories from the database
   - B) It prevents inference crashes if a new/unseen category appears at serving time by safely encoding it as all zeros
   - C) It reduces feature dimensionality by 50%

5. **Should `dvc.lock` be committed to Git?**
   - A) Yes — it links every Git commit to exact data/stage hashes
   - B) No — it should be in `.gitignore`

### Quiz Answer Key
- **1 → B:** `dvc.yaml` is the recipe; `dvc.lock` is the exact frozen snapshot of hashes.
- **2 → B:** Stage-scoped `params:` keys in `dvc.yaml` prevent unnecessary re-execution of upstream data stages.
- **3 → B:** `remainder="drop"` ensures only the canonical 9 features pass to the estimator.
- **4 → B:** Unseen categories in production will not raise a `ValueError` during `transform()`.
- **5 → A:** Always commit `dvc.lock` to Git (never commit the large raw data files themselves).

---

## Part 2: 3 Hands-On Practical Assignments

### Assignment 1 — Inspect the DVC DAG & Verify Zero Leakage in Dependencies
**Task:** Run `uv run dvc dag` and `uv run dvc dag --dot` in PowerShell, and confirm from `dvc.yaml` that `eda` and `tune` depend **only** on `data/processed/train.parquet` (never `test.parquet`).
- **Hint:** Check the `deps:` block under `eda:` and `tune:` in `dvc.yaml`.

### Assignment 2 — Verify `get_feature_names()` Output Parity
**Task:** Add a unit test in `tests/unit/test_feature_pipeline.py` that fits `build_preprocessor()` on `_sample_feature_df()` and asserts that:
1. All 3 numeric columns (`tenure`, `MonthlyCharges`, `TotalCharges`) appear in `get_feature_names(preprocessor)`, and
2. At least one one-hot encoded `Contract_` column is present.
- **Hint:** Reuse `_sample_feature_df()`, `build_preprocessor()`, and `get_feature_names()`.

### Assignment 3 — Prove Parameter Scoping with `split.seed`
**Task:** Temporarily change `split.seed` from `42` to `99` in `params.yaml`, run `uv run dvc status`, note which stages become dirty vs. stay cached, and then revert `split.seed` back to `42`.
- **Hint:** Only stages depending on `split` (and their downstream stages) should show up in `dvc status`!

---

## Part 3: Solutions (Try First!)

### Solution 1 — Inspect DAG & Verify Zero Holdout Leakage
```powershell
uv run dvc dag
Select-String -Path dvc.yaml -Pattern "test\.parquet"
```
Expected result: `test.parquet` appears **only** as an `out:` of `split` and a `dep:` of `train_eval` — never in `eda` or `tune`!

### Solution 2 — Unit Test for `get_feature_names()`
Add to `tests/unit/test_feature_pipeline.py`:
```python
def test_get_feature_names_includes_numeric_and_encoded_contract() -> None:
    df = _sample_feature_df()
    preprocessor = build_preprocessor().fit(df)
    names = get_feature_names(preprocessor)

    assert {"tenure", "MonthlyCharges", "TotalCharges"}.issubset(set(names))
    assert any(name.startswith("Contract_") for name in names)
```
Run it:
```powershell
uv run pytest tests/unit/test_feature_pipeline.py -k feature_names -v
```

### Solution 3 — Parameter Scoping Experiment (`split.seed`)
1. Change `seed: 42` → `seed: 99` under `split:` in `params.yaml`.
2. Run:
```powershell
uv run dvc status
```
3. Observe: `ingest`, `validate`, and `clean` are **completely untouched (cached)**, while `split` (and downstream `eda`, `tune`, `train_eval`) report `changed params (params.yaml: split.seed)`.
4. Revert `seed: 99` back to `seed: 42` and re-run `uv run dvc status` → `Data and pipelines are up to date.`
