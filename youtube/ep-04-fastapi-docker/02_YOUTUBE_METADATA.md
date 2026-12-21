# Episode 4 YouTube Metadata, Thumbnails & Production Checklist (`ep-04-fastapi-docker`)

## 1. High-CTR YouTube Title Options

1. **(Recommended)** `End-to-End MLOps on Windows 11 (Ep 4): Fail-Closed FastAPI, Streamlit 9-Field UI & Multi-Stage uv Docker`
2. `Deploy ML Models the RIGHT Way! FastAPI (/ready 503), Local SHAP, Batch CSV & Docker (Ep 4 | Hinglish)`
3. `Stop Putting /train in FastAPI! Production ML Serving with Pydantic, Structlog & Docker Compose (Ep 4)`

---

## 2. YouTube Video Description (Copy-Paste Ready)

```text
Welcome to Episode 4 of the End-to-End Telco Churn MLOps Crash Course (6-part series) on Windows 11!

In this episode, we turn our registered MLflow @champion model (MODEL_VERSION=1) into a production-ready serving stack with FastAPI, Streamlit, and multi-stage non-root Docker containers:
- Fail-closed FastAPI: /health (200) vs /ready (503 if pinned MODEL_VERSION fails to load — zero silent stub fallback!)
- Immutable MODEL_VERSION + app_version/git_sha lineage on /ready
- Single /predict with strict 9-feature Pydantic validation & local per-customer SHAP drivers
- Bounded /predict/batch CSV scoring (10 MB / 5,000 rows, threadpool-safe, crisp 422 errors)
- Production-safe stdout JSON logging via structlog (zero raw customer PII logged)
- Streamlit 9-field Risk Gauge UI (with explicit TotalCharges estimation toggle) + Batch CSV Scoring tab
- Multi-stage uv Dockerfiles (non-root appuser + Trivy OS hardening) & Docker Compose

GitHub Repository (Star & Clone):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops

Episode 4 Kit (Script, Quizzes, Assignments, Solutions & Interactive HTML Visualizer):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops/tree/main/youtube/ep-04-fastapi-docker

---
CHAPTERS
00:00 Part 1 — Hook: 3 Dangerous Serving Shortcuts Beginners Make
02:30 Part 2 — Fail-Closed Architecture & Request Lifecycle (Interactive Visual)
06:00 Part 3 — Code Walkthrough: Contracts, Predictor, Logging & FastAPI App
12:30 Part 4 — Camera Demo 1: Fail-Closed 503 vs Live MODEL_VERSION=1 & Swagger
18:00 Part 5 — Camera Demo 2: Streamlit 9-Field Risk Gauge & Batch CSV UI
22:30 Part 6 — Multi-Stage Non-Root uv Dockerfiles & Docker Compose
27:00 Part 7 — Automated FastAPI Contract Tests (pytest)
29:00 Part 8 — Common Mistakes & Windows 11 Troubleshooting
30:30 Part 9 — 5 Interactive Quizzes (Comment Your Score!)
32:00 Part 10 — 3 Hands-On Assignments (Hints + Solutions in Repo)
33:00 Part 11 — Summary & Episode 5 Teaser (3-Workflow CI/CT/CD + Render)

---
FREE TOOLS & OFFICIAL DOCUMENTATION
- FastAPI Documentation: https://fastapi.tiangolo.com/
- Streamlit Docs: https://docs.streamlit.io/
- Docker Multi-Stage Builds: https://docs.docker.com/build/building/multi-stage/
- uv in Docker (Astral Official Guide): https://docs.astral.sh/uv/guides/integration/docker/
- Structlog Structured Logging: https://www.structlog.org/

---
Comment your Quiz score (out of 5) below and subscribe to Santosh Analytics for Episode 5 (GitHub Actions CI/CT/CD, uv audit, Trivy, CML & Render Cloud Deployment)!

#MLOps #FastAPI #Streamlit #Docker #Python #MachineLearning #Hinglish #SantoshAnalytics
```

---

## 3. Thumbnail Concepts (For Kreo Owl 4K Pro)

### Concept A (Recommended — "Risk Gauge + Fail-Closed 503")
- **Left Half:** Streamlit Plotly Risk Gauge at `88.6% HIGH` with local SHAP horizontal bars + glowing green `200 OK (v1)` badge.
- **Right Half:** Santosh pointing at the gauge with an energized smile.
- **Big Bold Text:** `MLOps EP 4` (emerald badge) + `FASTAPI + DOCKER` + `PRODUCTION SERVING`.

### Concept B ("No /train, No Stubs")
- **Visual:** Red `/ready -> 503` card vs Green `MODEL_VERSION=1 -> 200` card + Docker whale icon.
- **Text:** `PRODUCTION FASTAPI` + `FAIL-CLOSED ML` + `EP 4`.

### Concept C ("Multi-Stage Docker")
- **Visual:** Slim `uv` multi-stage diagram from `04_interactive_serving_and_docker_visualizer.html` (`non-root appuser`).
- **Text:** `DOCKERIZE ML` + `FASTAPI + STREAMLIT` + `EP 4`.

---

## 4. Production Setup Checklist (Windows 11 + OBS Studio + DaVinci Resolve Free)
- **Interactive Visuals:**
  - Open `youtube/ep-01-setup-eda/04_interactive_architecture_diagram.html?zone=4&hud=0` for the Episode 4 Zone 4 spotlight intro.
  - Open `youtube/ep-04-fastapi-docker/04_interactive_serving_and_docker_visualizer.html` in Chrome (`1` = Fail-Closed Request Simulator, `2` = Multi-Stage Docker Comparison, `H` = HUD hide, `D` = Dark/Light mode).
- **Split-Screen Tip:** Keep FastAPI Uvicorn terminal visible next to Chrome when clicking *"Score Customer"* in Streamlit so viewers see the live structured JSON stdout log appear instantly!
- **Camera & Mic:** Kreo Owl 4K Pro PiP bottom-right (`22%` width), Hollyland Lark A1 leveled to **-14 LUFS**.
