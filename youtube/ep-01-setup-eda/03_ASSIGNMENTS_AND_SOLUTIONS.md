# Episode 1 — Quizzes, Practical Assignments & Solutions (`ep-01-setup-eda`)

Try every quiz and assignment on your own before scrolling down to the **Solutions** section!

---

## Part 1: 5-Question Quiz (Self-Check)

1. **Why does `TotalCharges` load as a string (`object`) in the untouched IBM Telco CSV?**
   - A) It contains `$` signs
   - B) ~11 rows with `tenure == 0` contain a blank space `" "`
   - C) It has negative numbers

2. **Why does `src/telco_churn/data/eda.py` read `data/processed/train.parquet` instead of `telco_clean.parquet`?**
   - A) To speed up Plotly rendering
   - B) To prevent data leakage from the locked 20% holdout test set into EDA decisions
   - C) Because `test.parquet` has missing values

3. **What happens if someone adds `classification_threshold: 0.50` to `params.yaml`?**
   - A) It overrides the OOF threshold silently
   - B) `configs/settings.py` raises a Pydantic `ValidationError` because `extra="forbid"` is enforced
   - C) `dvc repro` ignores it

4. **In an imbalanced dataset with 26.54% churn, a dummy model predicting "No Churn" for every customer gets what Accuracy and Recall?**
   - A) 73.46% Accuracy, 0.00% Churn Recall
   - B) 26.54% Accuracy, 100% Churn Recall
   - C) 50.00% Accuracy, 50.00% Churn Recall

5. **Why do we NOT run `dvc add data/raw/telco_churn.csv` (creating `data/raw.dvc`)?**
   - A) DVC does not support CSV files
   - B) `ingest` in `dvc.yaml` already owns `data/raw/telco_churn.csv` as an output, and DVC rejects overlapping outputs

### Quiz Answer Key
- **1 → B:** The 11 `tenure == 0` customers have `" "` in `TotalCharges`. `validate --mode strict` catches them visibly; `validate --mode pipeline` permits blanks *only* when `tenure == 0`.
- **2 → B:** Locking the 20% holdout immediately after `clean` guarantees zero leakage.
- **3 → B:** Strict Pydantic v2 config (`_StrictModel` with `extra="forbid"`) prevents silent typos and hardcoded static thresholds.
- **4 → A:** This is the **~73% Accuracy Trap** — why Episode 3 optimizes PR-AUC and Recall instead of raw Accuracy.
- **5 → B:** Single DVC ownership prevents overlapping output errors between `.dvc` files and `dvc.yaml` stages.

---

## Part 2: 3 Hands-On Practical Assignments

### Assignment 1 — Catch Negative `MonthlyCharges` with Pandera
**Task:** Write a unit test in `tests/unit/test_validation_and_clean.py` proving that a row with `MonthlyCharges = -10.0` fails `validate_raw_df(df, mode="pipeline")`.
- **Hint:** Reuse `_sample_raw_df()`, set `df.loc[2, "MonthlyCharges"] = -10.0`, and assert `pytest.raises((SchemaError, SchemaErrors))`.

### Assignment 2 — Add `PaperlessBilling` Churn Breakdown to `eda.py`
**Task:** Extend `build_eda_summary()` in `src/telco_churn/data/eda.py` to include `"PaperlessBilling"` in `churn_rate_by_category`, re-run `eda.py`, and inspect `reports/eda/summary.json`. Do paperless billing customers churn more or less?
- **Hint:** Look at the tuple `("Contract", "InternetService", "PaymentMethod")` in `src/telco_churn/data/eda.py`.

### Assignment 3 — Test the 9-Feature Serving Contract Against Invalid Categories
**Task:** Using `uv run python -c ...` (or a new pytest test), try validating a `CustomerFeatures` payload with `PaymentMethod="Bitcoin"` and verify Pydantic raises a `ValidationError`.
- **Hint:** Import `CustomerFeatures` from `telco_churn.contracts.features` and call `CustomerFeatures.model_validate(...)`.

---

## Part 3: Solutions (Don't Peek Until You Try!)

### Solution 1 — Negative `MonthlyCharges` Unit Test
Add this test function to `tests/unit/test_validation_and_clean.py`:
```python
def test_pipeline_validation_rejects_negative_monthly_charges() -> None:
    df = _sample_raw_df()
    df.loc[2, "MonthlyCharges"] = -10.0
    with pytest.raises((SchemaError, SchemaErrors)):
        validate_raw_df(df, mode="pipeline")
```
Run it on Windows 11 PowerShell:
```powershell
uv run pytest tests/unit/test_validation_and_clean.py -k negative_monthly_charges
```

### Solution 2 — Add `PaperlessBilling` to `eda.py`
In `src/telco_churn/data/eda.py`, update the loop inside `build_eda_summary`:
```python
    for col in ("Contract", "InternetService", "PaymentMethod", "PaperlessBilling"):
        rates = train_df.groupby(col, observed=False)[target].mean().round(4).to_dict()
        churn_by_category[col] = {str(k): float(v) for k, v in rates.items()}
```
Re-run EDA and inspect the JSON:
```powershell
uv run python -m telco_churn.data.eda
Get-Content reports\eda\summary.json
```
*(Observation: Customers with `PaperlessBilling = "Yes"` churn at ~33.6% vs ~16.3% for `"No"` — roughly 2x higher!)*

### Solution 3 — Contract Validation Check on PowerShell
```powershell
uv run python -c "from telco_churn.contracts.features import CustomerFeatures; CustomerFeatures(tenure=6, MonthlyCharges=70.0, TotalCharges=420.0, Contract='Month-to-month', InternetService='DSL', OnlineSecurity='No', TechSupport='No', PaymentMethod='Bitcoin', PaperlessBilling='Yes')"
```
Expected result: Pydantic raises `ValidationError` listing the 4 allowed `PaymentMethod` literals (`'Electronic check'`, `'Mailed check'`, `'Bank transfer (automatic)'`, `'Credit card (automatic)'`).
