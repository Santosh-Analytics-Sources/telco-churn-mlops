# Episode 3 YouTube Metadata, Thumbnails & Production Checklist (`ep-03-optuna-mlflow`)

## 1. High-CTR YouTube Title Options

1. **(Recommended)** `End-to-End MLOps on Windows 11 (Ep 3): Optuna, LightGBM, OOF Thresholds, SHAP & MLflow @champion Gate`
2. `73.5% Accuracy = 0% Recall! Production ML Tuning with Optuna, SHAP & MLflow Registry (Ep 3 | Hinglish)`
3. `Stop Using 0.50 Thresholds! OOF Threshold Policy + MLflow Promotion Gate Explained (Ep 3)`

---

## 2. YouTube Video Description (Copy-Paste Ready)

```text
Welcome to Episode 3 of the End-to-End Telco Churn MLOps Crash Course (6-part series) on Windows 11!

In this episode, we expose the 73.46% Accuracy Trap and build a production-governed training, tuning, explainability, and MLflow registry pipeline on laptop CPU (~25s runtime, NO GPU required):
- Baseline Showdown: DummyClassifier (73.46% accuracy / 0% recall!) vs Balanced LogisticRegression vs Optuna-tuned LightGBM (PR-AUC 0.6596, Recall 75.4%, Precision 54.0%)
- Anti-Gaming OOF Threshold Policy (target_recall: 0.65 + min_precision: 0.45) fitted strictly on out-of-fold predictions
- Diagnostics: Holdout threshold curve, Brier score calibration curve, global SHAP drivers & illustrative retention economics
- Fairness Slice Audit (Contract & SeniorCitizen with positive counts)
- MLflow Model Registry Promotion Gate (@champion vs @challenger) + auto-generated MODEL_CARD.md + SQLite integration test

GitHub Repository (Star & Clone):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops

Episode 3 Kit (Script, Quizzes, Assignments, Solutions & Interactive HTML Visualizer):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops/tree/main/youtube/ep-03-optuna-mlflow

---
CHAPTERS
00:00 Part 1 — Hook: 73.46% Accuracy with 0% Churn Recall!
02:30 Part 2 — Accuracy Trap & OOF Threshold Policy (Interactive Lab)
06:30 Part 3 — Optuna TPE + Nested MLflow Runs (Zero Test Leakage)
11:00 Part 4 — Holdout Showdown: Dummy vs LogReg vs LightGBM
16:00 Part 5 — SHAP Explainability, Calibration & Fairness Slice Audit
20:30 Part 6 — MLflow Model Registry & @champion Promotion Gate
25:00 Part 7 — Exploring MLflow UI & SQLite Integration Tests
28:00 Part 8 — Common Mistakes & Windows 11 Troubleshooting
29:30 Part 9 — 5 Interactive Quizzes (Comment Your Score!)
31:30 Part 10 — 3 Practical Assignments (Hints + Solutions in Repo)
32:30 Part 11 — Summary & Episode 4 Teaser (FastAPI + Streamlit + Docker)

---
FREE TOOLS & OFFICIAL DOCUMENTATION
- Optuna Hyperparameter Optimization: https://optuna.readthedocs.io/
- LightGBM Python API: https://lightgbm.readthedocs.io/
- MLflow Model Registry & Aliases: https://mlflow.org/docs/latest/model-registry.html
- SHAP Explainability Docs: https://shap.readthedocs.io/
- Scikit-learn Precision-Recall & Calibration: https://scikit-learn.org/stable/modules/calibration.html

---
Comment your Quiz score (out of 5) below and subscribe to Santosh Analytics for Episode 4 (FastAPI fail-closed serving, Streamlit 9-field UI & Docker Compose)!

#MLOps #MLflow #Optuna #LightGBM #SHAP #MachineLearning #Hinglish #SantoshAnalytics
```

---

## 3. Thumbnail Concepts (For Kreo Owl 4K Pro)

### Concept A (Recommended — "73.5% Accuracy Trap")
- **Left Half:** Split comparison card — Red warning box: `Dummy: 73.5% Acc | 0% Recall` vs Green winner box: `LightGBM: 75.4% Recall | @champion`.
- **Right Half:** Santosh pointing at the red `0% Recall` with a shocked/knowing look.
- **Big Bold Text:** `MLOps EP 3` (purple badge) + `73% ACCURACY TRAP` + `OPTUNA + MLFLOW`.

### Concept B ("Promotion Gate Visual")
- **Visual:** Clean `@champion` green shield blocking a red `Weak Model -> @challenger` arrow + SHAP bar chart peek.
- **Text:** `PROTECT PROD ML` + `MLFLOW @CHAMPION` + `EP 3`.

### Concept C ("Stop Using 0.50!")
- **Visual:** Precision/Recall threshold curve from `04_interactive_oof_threshold_and_gate_visualizer.html` with bright red `0.50` crossed out and `OOF 0.5124` glowing.
- **Text:** `STOP USING 0.50` + `OOF THRESHOLDS` + `EP 3`.

---

## 4. Production Setup Checklist (Windows 11 + OBS Studio + DaVinci Resolve Free)
- **Interactive Visuals:**
  - Open `youtube/ep-01-setup-eda/04_interactive_architecture_diagram.html?zone=3&hud=0` for the Episode 3 Zone 3 spotlight intro.
  - Open `youtube/ep-03-optuna-mlflow/04_interactive_oof_threshold_and_gate_visualizer.html` in Chrome (`1` = Interactive OOF Threshold Lab, `2` = MLflow `@champion` Promotion Gate Simulator, `H` = HUD hide, `D` = Dark/Light mode).
- **Camera & Mic:** Kreo Owl 4K Pro PiP bottom-right (`22%` width), Hollyland Lark A1 leveled to **-14 LUFS**.
- **Terminal & MLflow UI:** PowerShell `16pt` font; remember `$env:MPLCONFIGDIR = ".dvc/tmp/mpl"` on Windows before running `tune` / `train` for instant Matplotlib rendering.
