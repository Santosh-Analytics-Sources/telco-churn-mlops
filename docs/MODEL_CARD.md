# Model Card — `telco-churn-classifier`

- **Updated:** 2026-12-18 02:43 UTC
- **Registered Version:** `v1` (`@champion`)
- **MLflow Run ID:** `2999bf9f219146ea89c382856b8cf5d5`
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

| Slice | Count | Churn Rate | Recall | Precision | FPR |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `Contract=Month-to-month` | 773 | 42.56% | 85.11% | 54.05% | 53.60% |
| `Contract=One year` | 300 | 12.00% | 5.56% | 50.00% | 0.76% |
| `Contract=Two year` | 336 | 2.68% | 0.00% | 0.00% | 0.00% |
| `SeniorCitizen=0` | 1187 | 23.25% | 72.46% | 51.41% | 20.75% |
| `SeniorCitizen=1` | 222 | 44.14% | 83.67% | 61.65% | 41.13% |

## Known Limitations
- Trained on static IBM Telco Churn snapshot (~7,043 rows); requires periodic drift monitoring.
- Operating threshold is tuned strictly on OOF predictions (`target_recall` + `min_precision`).
