# Episode 1 YouTube Metadata, Thumbnails & Production Checklist (`ep-01-setup-eda`)

## 1. High-CTR YouTube Title Options

1. **(Recommended)** `End-to-End MLOps Project on Windows 11 (Ep 1): uv, Pydantic Contracts, Pandera & Leak-Free EDA`
2. `Stop Building ML in Notebooks! Production MLOps Setup with uv, Pandera & Plotly (Ep 1 | Hinglish)`
3. `Real-World MLOps Crash Course (Ep 1): Catching Corrupt Data with Pandera + Zero-Leakage EDA`

---

## 2. YouTube Video Description (Copy-Paste Ready)

```text
Welcome to Episode 1 of the End-to-End Telco Churn MLOps Crash Course (6-part series) — built completely on Windows 11 CPU with free, open-source tools (NO GPU, NO Kubernetes bloat)!

In this episode, we move beyond Jupyter Notebooks and build a real production-ready data foundation:
- Fast, deterministic Python packaging with uv + src-layout
- Single source of truth config using params.yaml + Pydantic v2
- Canonical 9-feature contract shared across training, FastAPI & Streamlit
- Live failure demo: Split Pandera validation catching 11 real whitespace TotalCharges rows in the IBM Telco dataset
- Strict 80/20 stratified holdout split + zero-leakage train-only interactive Plotly EDA

GitHub Repository (Star & Clone):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops

Episode 1 Kit (Script, Quizzes, Assignments, Solutions & Interactive HTML Visualizer):
https://github.com/Santosh-Analytics-Sources/telco-churn-mlops/tree/main/youtube/ep-01-setup-eda

---
CHAPTERS
00:00 Part 1 — Introduction & Hook (Why MLOps?)
02:00 Part 2 — Business Problem & Static Snapshot Honesty
04:00 Part 3 — Complete 6-Zone Architecture Walkthrough (Interactive Diagram)
07:00 Part 4 — Technology Stack & Why Each Tool Matters
09:00 Part 5 — Windows 11 Environment Setup (uv + uv.lock)
12:00 Part 6 — Production src-Layout Project Structure
14:00 Part 7 — Configuration (params.yaml + Pydantic) & 9-Feature Contract
18:00 Part 8 — Data Ingestion (IBM Telco CSV, Sole DVC Owner)
21:00 Part 9 — Live Demo: Split Pandera Validation Catches 11 Whitespace Rows!
25:00 Part 10 — Data Cleaning (Zero-Null Gate) & Locked 80/20 Split
29:00 Part 11 — Train-Only Plotly EDA & Quality Gates (ruff, mypy, pytest)
33:00 Part 12 — Episode Recap & Quick Quiz
34:00 Part 13 — Hands-On Assignment & Episode 2 Teaser (DVC DAG)

---
FREE TOOLS & OFFICIAL DOCUMENTATION
- uv (Astral Python Package Manager): https://docs.astral.sh/uv/
- Pydantic v2 Docs: https://docs.pydantic.dev/latest/
- Pandera DataFrame Validation: https://pandera.readthedocs.io/en/stable/
- Plotly Python Graphing Library: https://plotly.com/python/
- IBM Telco Customer Churn Dataset: https://github.com/IBM/telco-customer-churn-on-icp4d
- Ruff Linter & Formatter: https://docs.astral.sh/ruff/
- Mypy Static Type Checker: https://mypy.readthedocs.io/

---
Comment your Quiz score (out of 5) below and subscribe to Santosh Analytics for Episode 2 (DVC DAG Caching & Leak-Free ColumnTransformer)!

#MLOps #DataEngineering #Python #Pandera #uv #MachineLearning #Hinglish #SantoshAnalytics
```

---

## 3. Thumbnail Concepts (For Kreo Owl 4K Pro + High-CTR Layout)

### Concept A (Recommended — "Live Failure Hook")
- **Left Half:** Dark terminal snippet showing red `[validate:strict] FAILED` box highlighting `TotalCharges == " "` (23 failure cases) with a bright green arrow pointing to `PASSED (0 nulls)`.
- **Right Half:** Santosh pointing toward the red error with a surprised/focused expression (Kreo Owl 4K Pro cutout, subtle rim glow).
- **Big Bold Text (3 words max):** `MLOps EP 1` (yellow badge) + `STOP NOTEBOOK ML` (crisp white bold sans-serif).
- **Small Logos (bottom strip):** `uv` + `Pandera` + `Pydantic`.

### Concept B ("Architecture Blueprint")
- **Background:** Deep navy `#0f172a` with clean glowing flow: `RAW CSV` → `PANDERA` → `80/20 LOCK` → `EDA`.
- **Foreground:** Santosh on right side, confident expression.
- **Text:** `REAL MLOps` (white) / `FROM SCRATCH` (cyan `#38bdf8`) / `EP 1` badge.

### Concept C ("Windows 11 Beginner Angle")
- **Visual:** Clean VS Code + Plotly Churn chart glowing behind.
- **Text:** `END-TO-END MLOps` + `NO GPU NEEDED` (green pill) + `EP 1`.

---

## 4. Production Setup Checklist (Windows 11 + OBS Studio + DaVinci Resolve Free)

- **Camera (Kreo Owl 4K Pro):** 1080p60 or 4K30, lock exposure & white balance manually; place PiP cleanly in bottom-right corner (`22%` width) with thin rounded border so terminal left-side text is never covered.
- **Audio (Hollyland Lark A1):** Record clean mono/stereo track at -12 dB peak in OBS; target **-14 LUFS** integrated loudness in DaVinci Resolve Fairlight (or run your `santosh-video-editor` pre-edit pipeline).
- **Screen Readability:**
  - Windows Terminal font size: `16pt` (Cascadia Code / JetBrains Mono, high-contrast dark theme).
  - VS Code zoom: `Ctrl + =` twice (`125%` zoom) so `params.yaml` and Python code stay crisp on mobile phones!
  - Open `youtube/ep-01-setup-eda/04_interactive_architecture_diagram.html` in Chrome (or OBS Browser Source with `?zone=1&hud=0`) — press `1`–`6` to spotlight zones, `I` for Hinglish presenter cue card, `H` for clean HUD-free OBS recording, and `D` for Dark/Light mode.
