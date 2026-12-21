# Episode 6 (Grand Finale) YouTube Metadata, Thumbnails & Production Checklist (`ep-06-drift-loop`)

## 1. High-CTR YouTube Title Options

1. **(Recommended)** `End-to-End MLOps on Windows 11 (Ep 6 Finale): 3-Tier Evidently Drift, Delayed Labels & Governed CT Loop`
2. `What Happens AFTER Model Deployment? Data Drift, Concept Drift & Auto-Retrain Alerts (Ep 6 | Hinglish)`
3. `Closing the MLOps Loop (Ep 6): Evidently AI (drift_share=0.30), Recall Drop Alerts & GitHub Issues`

---

## 2. YouTube Video Description (Copy-Paste Ready)

```text
Welcome to the Grand Finale (Episode 6) of the End-to-End Telco Churn MLOps Crash Course on Windows 11!

Deployment is the beginning, not the end! In this finale, we build a mathematically clean 3-Tier Monitoring stack with Evidently AI and close the governed Continuous Training loop:
- Tier 1 (Input Data Drift): Explicit DataDriftPreset(drift_share=0.30) strictly on the 9 input features (never diluted with predictions)
- Tier 2 (Prediction Drift): Separate drift check on predicted_probability
- Tier 3 (Delayed-Label Performance): Evaluates live Recall, Precision, F1 & PR-AUC once >=100 actual churn labels arrive, alerting when Recall drops > 0.08
- Scientific Clarity: Separate --mode clean, --mode covariate (4 input features shifted, labels intact), and --mode drift (synthetic concept-drift test)
- Closed Governed CT Loop (`trigger_retrain.py`): Persists history.jsonl and supports --create-issue (human review) and --dispatch (`train.yml`)
- Full 37-test repository verification + 6-episode portfolio recap

GitHub Repository (Star & Clone):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops

Episode 6 Kit (Script, Quizzes, Assignments, Solutions & Interactive HTML Visualizer):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops/tree/main/youtube/ep-06-drift-loop

---
CHAPTERS
00:00 Part 1 — Hook: Deployment Is Just the Beginning!
02:30 Part 2 — 3-Tier Monitoring Architecture (Data vs Prediction vs Delayed Labels)
06:30 Part 3 — Scientific Honesty: Clean vs Covariate vs Synthetic Concept Drift
10:30 Part 4 — Camera Demo 1: Clean Healthy Baseline (0/9 Drifted, Recall 74.8%)
14:00 Part 5 — Camera Demo 2: Covariate & Full Drift (4/9 = 44.4% > 30%) + Evidently HTML
20:00 Part 6 — Closing the Governed CT Loop (trigger_retrain.py, history.jsonl & GitHub Issues)
24:00 Part 7 — Final Full 37-Test Suite Victory Run (ruff, mypy, pytest)
26:30 Part 8 — Common Monitoring Mistakes & Troubleshooting
28:00 Part 9 — 5 Interactive Quizzes (Comment Your Score!)
29:45 Part 10 — 3 Final Practical Assignments (Hints + Solutions in Repo)
30:45 Part 11 — Complete 6-Episode Series Recap & Bonus Part 2 Teaser!

---
FREE TOOLS & OFFICIAL DOCUMENTATION
- Evidently AI Documentation: https://docs.evidentlyai.com/
- Evidently DataDriftPreset Reference: https://docs.evidentlyai.com/presets/data-drift
- GitHub REST API (Issues & Workflow Dispatches): https://docs.github.com/en/rest/actions/workflows

---
Comment your final Quiz score (out of 5) and let me know if you want Bonus Part 2 episodes (Kubernetes `bonus-k8s` or Prometheus + Grafana `bonus-observability`)! Subscribe to Santosh Analytics!

#MLOps #EvidentlyAI #ModelMonitoring #DataDrift #ConceptDrift #Python #Hinglish #SantoshAnalytics
```

---

## 3. Thumbnail Concepts (For Kreo Owl 4K Pro)

### Concept A (Recommended — "44.4% DRIFT ALERT!")
- **Left Half:** Split comparison — Green `CLEAN: 0/9 Drifted | Recall 75%` vs Flashing Red `DRIFT: 4/9 (44.4%) | Recall 47% -> RETRAIN!`.
- **Right Half:** Santosh pointing at the red alert with an intense "caught it!" expression.
- **Big Bold Text:** `MLOps EP 6 FINALE` (red badge) + `CATCH MODEL DRIFT` + `EVIDENTLY AI`.

### Concept B ("Closed MLOps Loop")
- **Visual:** Glowing circular loop: `SERVE → 3-TIER DRIFT → GITHUB ISSUE → RETRAIN` with Evidently + GitHub Actions logos.
- **Text:** `CLOSE THE LOOP` + `3-TIER DRIFT` + `EP 6`.

### Concept C ("Evidently HTML Report")
- **Visual:** Blurred Evidently AI red/green drift dashboard behind bold text.
- **Text:** `MODEL DEGRADED?` + `EVIDENTLY + CT` + `EP 6`.

---

## 4. Production Setup Checklist (Windows 11 + OBS Studio + DaVinci Resolve Free)
- **Interactive Visuals:**
  - Open `youtube/ep-01-setup-eda/04_interactive_architecture_diagram.html?zone=6&hud=0` for the Episode 6 Zone 6 spotlight intro, and press `0` in Part 11 for the full 6-zone series finale recap!
  - Open `youtube/ep-06-drift-loop/04_interactive_3tier_drift_loop_visualizer.html` in Chrome (`1` = Live 3-Tier Simulator, `2` = Closed-Loop Governed CT Flow, `H` = HUD hide, `D` = Dark/Light mode).
- **Camera & Mic:** Kreo Owl 4K Pro PiP bottom-right (`22%` width), Hollyland Lark A1 leveled to **-14 LUFS**.
