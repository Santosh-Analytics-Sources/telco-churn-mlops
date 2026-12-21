# Model Card — `telco-churn-classifier`

- **Updated:** 2026-12-21 02:51 UTC
- **Registered Version:** `v1` (`@champion`)
- **MLflow Run ID:** `5d94aab6cfa5486e9e66d48362d7b317`
- **OOF Operating Threshold:** `0.5124`
- **Promotion Gate Status:** PROMOTED to `@champion`

## Holdout Model Comparison (Untouched 20% Test Split)

| Model | PR-AUC | ROC-AUC | Recall | Precision | F1 | Accuracy |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Dummy (`most_frequent`) | 0.2654 | 0.5000 | 0.0000 | 0.0000 | 0.0000 | 0.7346 |
| LogisticRegression (`balanced`) | 0.6406 | 0.8386 | 0.8075 | 0.5025 | 0.6195 | 0.7367 |
| **Optuna LightGBM** | **0.6596** | **0.8446** | **0.7540** | **0.5402** | **0.6295** | **0.7644** |

## Slice Fairness & Performance Audit

Demographics (`gender`, `SeniorCitizen`) and `customerID` are excluded from model features.
`SeniorCitizen` and `Contract` are audited on the untouched holdout split below:

| Slice | Count | Positives | Churn Rate | Recall | Precision | FPR |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| `Contract=Month-to-month` | 773 | 329 | 42.56% | 85.11% | 54.05% | 53.60% |
| `Contract=One year` | 300 | 36 | 12.00% | 5.56% | 50.00% | 0.76% |
| `Contract=Two year` | 336 | 9 | 2.68% | 0.00% | 0.00% | 0.00% |
| `SeniorCitizen=0` | 1187 | 276 | 23.25% | 72.46% | 51.41% | 20.75% |
| `SeniorCitizen=1` | 222 | 98 | 44.14% | 83.67% | 61.65% | 41.13% |

## Probability Calibration & Illustrative Business Impact
- **Brier Score (Holdout, raw LightGBM probabilities):** `0.1546`
- Probabilities reflect class-weighted LightGBM scores (`scale_pos_weight`) audited via
  `reports/evaluation/calibration_curve.png` (not post-hoc calibrated in v1).
- Illustrative retention economics (₹300 cost, ₹5,000 churn value, 20% save rate — illustrative
  assumptions, not IBM dataset figures) are logged in `reports/evaluation/metrics.json`.

## Known Limitations
- **Static Snapshot Dataset:** The IBM Telco dataset (~7,043 rows) is a static snapshot, not a
  chronological sequence. The 80/20 holdout evaluates held-out customers rather than future months;
  temporal production requires observation timestamps, feature windows, and temporal splits.
- **Fairness Caveat:** Excluding demographic columns (`gender`, `SeniorCitizen`) does **not**
  guarantee fairness because correlated proxy features can still encode group disparities.
- Operating threshold is tuned strictly on OOF predictions (`target_recall` + `min_precision`).
