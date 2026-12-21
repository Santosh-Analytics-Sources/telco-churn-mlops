# Episode 3 — Quizzes, Practical Assignments & Solutions (`ep-03-optuna-mlflow`)

Try every quiz and hands-on assignment before scrolling down to the **Solutions** section!

---

## Part 1: 5-Question Quiz (Self-Check)

1. **Why do we avoid hardcoding `classification_threshold: 0.50` in `params.yaml`?**
   - A) YAML does not support floating-point numbers
   - B) On imbalanced churn data, `0.50` may miss business recall/precision targets; fitting the threshold on OOF validation predictions aligns the cutoff with explicit `target_recall` and `min_precision` policies
   - C) LightGBM always outputs probabilities above 0.50

2. **What problem does `min_precision: 0.45` prevent in `select_oof_threshold()`?**
   - A) It prevents degenerate low thresholds (e.g., `0.01`) that achieve 100% recall simply by flagging every customer as churn
   - B) It speeds up Optuna trials
   - C) It removes missing values

3. **Why is `DummyClassifier(strategy="most_frequent")` scoring 73.46% accuracy a trap?**
   - A) Because it overfits to `customerID`
   - B) Because 73.46% of customers do not churn, so predicting "Stay" for everyone gives 73.46% accuracy with **0.00% churn recall**
   - C) Because it uses too much memory

4. **Current `@champion` has `PR-AUC = 0.6596`. A new candidate scores `PR-AUC = 0.6620`, `Recall = 0.76`, `Precision = 0.55`. With `min_improvement: 0.005`, what happens in `register.py`?**
   - A) It replaces `@champion` immediately
   - B) The gate fails (`0.6620 < 0.6596 + 0.005`), so it is assigned `@challenger` and `@champion` remains safely untouched
   - C) The MLflow database is deleted

5. **Why is `reports/evaluation/threshold_curve.png` labeled "Holdout Diagnostic"?**
   - A) Because we pick our final threshold by looking at that holdout curve
   - B) Because the threshold was already selected strictly on OOF training predictions; the holdout curve is only a post-hoc diagnostic check (never used for tuning)

### Quiz Answer Key
- **1 → B:** Policy-driven OOF thresholding prevents static-threshold myopia without touching the test set.
- **2 → A:** Without `min_precision`, optimizing recall alone collapses to threshold `0.0`.
- **3 → B:** Imbalanced classification must be evaluated with PR-AUC, Recall, and Precision — never accuracy alone.
- **4 → B:** Every gate rule (including `min_improvement`) must pass to move `@champion`.
- **5 → B:** Never pick hyperparameters or thresholds from the holdout test set.

---

## Part 2: 3 Hands-On Practical Assignments

### Assignment 1 — Test the `min_precision` Floor in the Promotion Gate
**Task:** Add a unit test to `tests/unit/test_threshold_and_eval.py` proving that a candidate with high `pr_auc = 0.72` and `recall = 0.85` but low `precision = 0.40` (`< 0.45`) is **blocked** by `evaluate_promotion_gate()`.
- **Hint:** Reuse `PromotionConfig(min_pr_auc=0.63, min_recall=0.65, min_precision=0.45, min_improvement=0.005)`.

### Assignment 2 — Compare Illustrative Business Impact Across 3 Thresholds
**Task:** Run a short PowerShell one-liner loading `reports/monitoring/reference.parquet` and calling `compute_business_impact()` at thresholds `0.30`, `0.5124`, and `0.75`. Which threshold maximizes illustrative expected net retention benefit?
- **Hint:** Import `compute_business_impact` from `telco_churn.models.evaluate`; `reference.parquet` has `Churn` and `predicted_probability`.

### Assignment 3 — Inspect Contract-Level Slice Recall & Positive Counts
**Task:** Inspect `reports/evaluation/slice_audit.json` (or `docs/MODEL_CARD.md`) and explain why `Contract=Two year` has much lower recall than `Contract=Month-to-month`.
- **Hint:** Look at the `positives` count and `positive_rate` for `Two year` vs `Month-to-month`.

---

## Part 3: Solutions (Try First!)

### Solution 1 — Promotion Gate Precision Floor Unit Test
Add to `tests/unit/test_threshold_and_eval.py`:
```python
def test_promotion_gate_blocks_low_precision_candidate() -> None:
    promo = PromotionConfig(
        min_pr_auc=0.63,
        min_recall=0.65,
        min_precision=0.45,
        min_improvement=0.005,
    )
    noisy = {"pr_auc": 0.72, "recall": 0.85, "precision": 0.40}
    passed, reasons = evaluate_promotion_gate(noisy, promo, current_champion_pr_auc=None)
    assert passed is False
    assert any("Precision" in r for r in reasons)
```
Run it:
```powershell
uv run pytest tests/unit/test_threshold_and_eval.py -k low_precision -v
```

### Solution 2 — Compare Illustrative Retention Economics Across Thresholds
```powershell
uv run python -c "import pandas as pd; from telco_churn.models.evaluate import compute_business_impact; df = pd.read_parquet('reports/monitoring/reference.parquet'); [print(t, compute_business_impact(df['Churn'], df['predicted_probability'], t)) for t in (0.30, 0.5124, 0.75)]"
```
Observe how a too-low threshold (`0.30`) over-targets loyal customers (wasting campaign spend), while a too-high threshold (`0.75`) misses too many true churners — the OOF operating point (`0.5124`) strikes a strong net-benefit balance!

### Solution 3 — Contract Slice Audit Analysis
```powershell
Get-Content reports\evaluation\slice_audit.json
```
`Contract=Two year` has a very low base churn rate (~3%, only ~10 positive churners in the holdout split), so a single global probability cutoff (`0.5124`) flags far fewer two-year customers than month-to-month customers (~42% churn rate). Showing exact positive counts prevents jumping to misleading conclusions from small-sample slice percentages!
