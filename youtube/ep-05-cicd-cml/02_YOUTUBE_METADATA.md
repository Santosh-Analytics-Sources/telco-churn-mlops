# Episode 5 YouTube Metadata, Thumbnails & Production Checklist (`ep-05-cicd-cml`)

## 1. High-CTR YouTube Title Options

1. **(Recommended)** `End-to-End MLOps on Windows 11 (Ep 5): 3-Workflow CI/CT/CD with GitHub Actions, uv audit, Trivy, CML & Render`
2. `CI vs CT vs CD for Machine Learning! Automated PR Reports (CML), GHCR & One-Click Rollback (Ep 5 | Hinglish)`
3. `Production MLOps Security & Deployment (Ep 5): Trivy, uv audit, Immutable MODEL_VERSION & Render Cloud`

---

## 2. YouTube Video Description (Copy-Paste Ready)

```text
Welcome to Episode 5 of the End-to-End Telco Churn MLOps Crash Course (6-part series) on Windows 11!

In this episode, we automate quality, security, continuous training, and immutable cloud deployments using 3 least-privilege GitHub Actions workflows:
- ci.yml (CI): ruff, mypy, uv audit (OSV vulnerability scan), pytest (37 tests), Docker container smoke test (/health 200 & fail-closed /ready 503), and Trivy container CVE scan
- train.yml (CT + CML): Runs `dvc repro train_eval` on PRs (protecting @champion!) and posts automated metric tables, confusion matrix & SHAP plots directly in PR comments
- release.yml (CD + Render): Resolves @champion -> immutable integer MODEL_VERSION, pushes GHCR SHA images, propagates MODEL_VERSION + exact imageUrl via Render API, verifies live /ready, and enables one-click rollback via workflow_dispatch
- render.yaml Blueprint (`runtime: image`, `healthCheckPath: /ready`) + docs/RUNBOOK.md free-tier notes

GitHub Repository (Star & Clone):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops

Episode 5 Kit (Script, Quizzes, Assignments, Solutions & Interactive HTML Visualizer):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops/tree/main/youtube/ep-05-cicd-cml

---
CHAPTERS
00:00 Part 1 — Hook: Why Software CI/CD Isn't Enough for ML (CI vs CT vs CD)
02:30 Part 2 — 3-Workflow Architecture & Least-Privilege Permissions
06:00 Part 3 — Deep Dive ci.yml: ruff, mypy, uv audit, Container Smoke & Trivy
11:30 Part 4 — Deep Dive train.yml: PR-Safe Continuous Training + CML Reports
16:00 Part 5 — Deep Dive release.yml & render.yaml: GHCR SHA + MODEL_VERSION
22:00 Part 6 — Live Demo: --resolve-champion, Workflow Tests & Green GitHub Actions
25:30 Part 7 — One-Click Rollback Demo & Render Free-Tier Reality
28:00 Part 8 — Common GitHub Actions & Render Mistakes
29:30 Part 9 — 5 Interactive Quizzes (Comment Your Score!)
31:00 Part 10 — 3 Practical Assignments (Hints + Solutions in Repo)
32:00 Part 11 — Summary & Episode 6 Grand Finale Teaser (3-Tier Drift Loop)

---
FREE TOOLS & OFFICIAL DOCUMENTATION
- GitHub Actions Docs: https://docs.github.com/en/actions
- CML (Continuous Machine Learning): https://cml.dev/doc
- Trivy Container Scanner: https://trivy.dev/
- uv audit Docs: https://docs.astral.sh/uv/
- GitHub Container Registry (GHCR): https://docs.github.com/en/packages/working-with-a-github-packages-registry/working-with-the-container-registry
- Render Blueprints (`render.yaml`): https://docs.render.com/blueprint-spec

---
Comment your Quiz score (out of 5) below and subscribe to Santosh Analytics for the Grand Finale Episode 6 (3-Tier Evidently Drift Monitoring & Governed Retrain Loop)!

#MLOps #GitHubActions #CICD #CML #Trivy #Render #Docker #Hinglish #SantoshAnalytics
```

---

## 3. Thumbnail Concepts (For Kreo Owl 4K Pro)

### Concept A (Recommended — "CI / CT / CD Green Check")
- **Left Half:** Three stacked glowing workflow pills: `CI ✓ (uv audit + Trivy)` → `CT ✓ (CML PR Report)` → `CD ✓ (GHCR + Render v1)`.
- **Right Half:** Santosh smiling with thumbs up / pointing at the green checks.
- **Big Bold Text:** `MLOps EP 5` (amber badge) + `CI / CT / CD` + `CLOUD DEPLOY`.

### Concept B ("One-Click Rollback")
- **Visual:** `v2 ⚠ → Rollback → v1 ✓` arrow with GitHub Actions + Render logos.
- **Text:** `SAFE ML DEPLOYS` + `1-CLICK ROLLBACK` + `EP 5`.

### Concept C ("CML PR Report")
- **Visual:** GitHub PR comment showing metric table + SHAP plot + green Trivy shield.
- **Text:** `AUTOMATE ML PRs` + `CML + TRIVY` + `EP 5`.

---

## 4. Production Setup Checklist (Windows 11 + OBS Studio + DaVinci Resolve Free)
- **Interactive Visuals:**
  - Open `youtube/ep-01-setup-eda/04_interactive_architecture_diagram.html?zone=5&hud=0` for the Episode 5 Zone 5 spotlight intro.
  - Open `youtube/ep-05-cicd-cml/04_interactive_cicd_and_rollback_visualizer.html` in Chrome (`1` = 3-Workflow Simulator, `2` = Production Release & One-Click Rollback Simulator, `H` = HUD hide, `D` = Dark/Light mode).
- **Live Browser Tab:** Keep your real green GitHub Actions run open in Chrome (`Santosh-Analytics-Sources/telco-churn-mlops/actions`) to show real `quality-and-tests` and `docker-smoke-and-trivy` checkmarks!
- **Camera & Mic:** Kreo Owl 4K Pro PiP bottom-right (`22%` width), Hollyland Lark A1 leveled to **-14 LUFS**.
