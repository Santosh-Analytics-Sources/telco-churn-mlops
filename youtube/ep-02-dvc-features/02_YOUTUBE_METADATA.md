# Episode 2 YouTube Metadata, Thumbnails & Production Checklist (`ep-02-dvc-features`)

## 1. High-CTR YouTube Title Options

1. **(Recommended)** `End-to-End MLOps on Windows 11 (Ep 2): DVC Pipeline DAG, Smart Caching & Leak-Free ColumnTransformer`
2. `Stop Re-Running Everything! DVC Caching + Zero-Leakage Feature Pipeline in Python (Ep 2 | Hinglish)`
3. `DVC + Scikit-learn Pipelines Explained Visually (Ep 2): Reproducible ML DAGs on Laptop CPU`

---

## 2. YouTube Video Description (Copy-Paste Ready)

```text
Welcome to Episode 2 of the End-to-End Telco Churn MLOps Crash Course (6-part series) on Windows 11!

In this episode, we turn our Episode 1 scripts into a fully reproducible, smart-cached DVC pipeline DAG and build a leak-free Scikit-learn ColumnTransformer feature pipeline:
- Why DVC + dvc.lock beats manual scripts and committing CSVs to Git
- Single DVC Owner Rule (ingest owns raw CSV — no overlapping data/raw.dvc!)
- Live Demo #1: Run `dvc repro` twice and watch every unchanged stage skip automatically
- Live Demo #2: Edit `tuning.n_trials` in params.yaml and prove data validation & cleaning are skipped
- Leak-free ColumnTransformer (SimpleImputer + StandardScaler + OneHotEncoder + remainder="drop") fitted strictly inside CV folds
- Unit tests proving unseen-category handling and audit-column exclusion

GitHub Repository (Star & Clone):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops

Episode 2 Kit (Script, Quizzes, Assignments, Solutions & Interactive HTML Visualizer):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops/tree/main/youtube/ep-02-dvc-features

---
CHAPTERS
00:00 Part 1 — Hook: Why Manual Scripts & Preprocessing Leakage Break ML
02:00 Part 2 — Why DVC? Data Versioning + DAG Caching Explained
05:00 Part 3 — Single DVC Owner Rule & Explicit Stage Params
07:00 Part 4 — Windows 11 DVC Hands-On, `dvc dag` & DagsHub Remote Setup
11:00 Part 5 — Camera Demo 1: `dvc repro` Twice (All Stages Skipped!)
14:30 Part 6 — Camera Demo 2: Edit `tuning.n_trials` -> Data Validation Skipped!
17:00 Part 7 — Preprocessing Leakage Trap & Leak-Free ColumnTransformer
22:30 Part 8 — Automated Feature Pipeline Tests (pytest, ruff, mypy)
25:00 Part 9 — Top 4 Beginner Mistakes & Windows 11 Troubleshooting
26:45 Part 10 — 5 Interactive Quizzes (Comment Your Score!)
28:30 Part 11 — 3 Hands-On Assignments (Hints + Solutions in Repo)
29:30 Part 12 — Summary & Episode 3 Teaser (73% Accuracy Trap + Optuna + MLflow)

---
FREE TOOLS & OFFICIAL DOCUMENTATION
- DVC (Data Version Control) Pipelines: https://dvc.org/doc/user-guide/pipelines
- DagsHub Free DVC & MLflow Hosting: https://dagshub.com/docs/
- Scikit-learn ColumnTransformer & Pipeline: https://scikit-learn.org/stable/modules/compose.html
- Preventing Data Leakage in Scikit-learn: https://scikit-learn.org/stable/common_pitfalls.html#data-leakage
- Apache Parquet Format: https://parquet.apache.org/docs/

---
Comment your Quiz score (out of 5) below and subscribe to Santosh Analytics for Episode 3 (Optuna, LightGBM, OOF Threshold, SHAP & MLflow @champion)!

#MLOps #DVC #ScikitLearn #DataLeakage #Python #MachineLearning #Hinglish #SantoshAnalytics
```

---

## 3. Thumbnail Concepts (For Kreo Owl 4K Pro)

### Concept A (Recommended — "Smart Caching Proof")
- **Left Half:** Dark terminal showing `Stage 'validate' didn't change, skipping` + `Data and pipelines are up to date.` in glowing emerald green, overlaid with a crisp `DVC` diamond logo.
- **Right Half:** Santosh pointing at the green skipped stages with an excited smile.
- **Big Bold Text:** `MLOps EP 2` (cyan badge) + `DVC SMART CACHE` (white bold) + `ZERO LEAKAGE` (amber accent).

### Concept B ("Leakage vs Leak-Free Split")
- **Visual:** Red `X` over `fit_transform(ALL DATA)` vs Green `✓` over `ColumnTransformer inside CV`.
- **Text:** `FIX DATA LEAKAGE` + `DVC + SKLEARN` + `EP 2`.

### Concept C ("DAG Visual")
- **Visual:** Glowing 6-node DVC DAG tree from `04_interactive_dvc_and_leakage_visualizer.html`.
- **Text:** `REPRODUCIBLE ML` + `DVC PIPELINE` + `EP 2`.

---

## 4. Production Setup Checklist (Windows 11 + OBS Studio + DaVinci Resolve Free)
- **Interactive Visuals:**
  - Open `youtube/ep-01-setup-eda/04_interactive_architecture_diagram.html?zone=2&hud=0` for the Episode 2 Zone 2 spotlight intro.
  - Open `youtube/ep-02-dvc-features/04_interactive_dvc_and_leakage_visualizer.html` in Chrome (`H` hides HUD for clean OBS feed; `1` switches to DVC Cache Simulator, `2` switches to Data Leakage vs. Leak-Free CV Simulator).
- **Camera & Mic:** Kreo Owl 4K Pro PiP in bottom-right (`22%` width), Hollyland Lark A1 leveled to **-14 LUFS** in DaVinci Resolve Free.
- **Terminal Clarity:** PowerShell at `16pt` font; VS Code zoomed to `125%` when showing `dvc.yaml` and `src/telco_churn/features/build_pipeline.py`.
