# Episode 5: Build an End-to-End MLOps Project | 3-Workflow CI/CT/CD, `uv audit`, Trivy, CML & Render Rollback

**Series:** End-to-End Telco Churn MLOps  
**Channel:** Santosh Analytics  
**Episode:** 05 – CI/CT/CD Automation, Security & Cloud Release (`ep-05-cicd-cml`)  
**Target duration:** 30–35 minutes  
**Language:** Hinglish (English technical terminology)  
**Audience:** Data Analysts, Data Scientists, ML Engineers and aspiring MLOps Engineers  
**Production Setup:** Windows 11 · OBS Studio · DaVinci Resolve Free · Kreo Owl 4K Pro · Hollyland Lark A1

---

# PART 1 – INTRODUCTION & HOOK (0:00–2:30)

[VISUAL: Quick montage — Green GitHub Actions `CI` run (`ruff`, `mypy`, `uv audit`, `pytest`, `Trivy`), CML bot comment on PR with Confusion Matrix & SHAP, GHCR immutable SHA image, and Render live `/ready` smoke test passing!]

**VOICEOVER:**

Namaste dosto! Welcome back to **Santosh Analytics** aur **Telco Churn MLOps** ke **Episode 5** mein!

Episode 4 mein humne FastAPI, Streamlit 9-Field UI aur multi-stage non-root Docker containers apne Windows laptop par chala liye.

Lekin real engineering teams mein ek laptop par chalna kaafi nahi hota!

- Jab koi teammate Pull Request open kare, toh automatically code lint, type-check, vulnerability scan aur container test kaun chalayega? → **CI (`ci.yml`)**!
- Jab koi `params.yaml` ya model code change kare, toh automatically `dvc repro` chala ke PR par metrics delta aur SHAP plot kaun comment karega — bina unreviewed `@champion` ko touch kiye? → **CT (`train.yml` + CML)**!
- Aur jab human approve kar de, toh `@champion` ko immutable integer `MODEL_VERSION` mein resolve karke exact GHCR SHA image Render cloud par deploy + smoke test + one-click rollback kaun karega? → **CD (`release.yml`)**!

Aaj ke Episode 5 mein hum teeno workflows ko real-world security aur governance ke saath master karenge!

[VISUAL: Display Episode 5 Title Card]

**Episode 5: 3-Workflow CI / CT / CD, Security & Render Deployment – Let's build it!**

---

# PART 2 – CI vs CT vs CD ARCHITECTURE (2:30–6:00)

[SCREEN: Open `youtube/ep-05-cicd-cml/04_interactive_cicd_and_rollback_visualizer.html` View 1 (`1`)]

Sabse pehle samajhte hain ki software engineering mein sirf **CI/CD** hota hai, lekin MLOps mein **CI / CT / CD** kyun hota hai:

1. **CI (`ci.yml` — Continuous Integration):** Har PR aur push par fast checks — `ruff`, `mypy`, `uv audit`, `pytest` (37 tests!), Docker API build, container smoke test (`/health` 200 & fail-closed `/ready` 503), aur **Trivy** CVE scan!
2. **CT (`train.yml` — Continuous Training):** Sirf tab chalta hai jab data/model/params change hon, ya weekly schedule, ya manual `workflow_dispatch`. PR par ye `dvc repro train_eval` chalata hai (taaki unreviewed PR kabhi `@champion` overwrite na kare!) aur **CML** se PR comment mein metric table + plots post karta hai!
3. **CD (`release.yml` — Continuous Delivery):** Manual `workflow_dispatch` (with optional `model_version` input) ya `v*` release tags par chalta hai, `environment: production` approval gate ke saath!

Notice kijiye har workflow mein **least-privilege `permissions:`** (`contents: read`) aur **pinned Action tags** hain — koi loose `@main` ya admin token nahi!

---

# PART 3 – DEEP DIVE `ci.yml`: QUALITY, `uv audit` & TRIVY (6:00–11:30)

[SCREEN: Open `.github/workflows/ci.yml` in VS Code at 125% zoom]

Chaliye `ci.yml` ke do jobs dekhte hain:

**Job 1: `quality-and-tests`**
- `uv sync --frozen` — lockfile se exact dependencies install.
- `uv run ruff check .` & `uv run ruff format --check .` — instant style & bug checks.
- `uv run mypy src configs` — 0 type errors across all 29 Python files!
- **`uv audit`** — OSV vulnerability database ke against poora `uv.lock` scan karta hai!
  - *Real-world story:* Jab humne pehli baar `uv audit` chalaya, isne 86 vulnerabilities pakdi thi! Humne `mlflow 3.18.2`, `pyarrow 26.0.1`, `pytest 9.2.0` upgrade karke saari 82 fixable CVEs khatam kar di, aur 4 currently unfixed transitive `orjson` advisories ko `--ignore-until-fixed` mark kiya — matlab jis din upstream fix aayega, CI khud alert kar dega!
- `uv run pytest` — saare 37 unit, contract, API, aur SQLite MLflow integration tests!

**Job 2: `docker-smoke-and-trivy`**
- `docker build -f docker/Dockerfile.api -t telco-churn-api:ci .`
- Live container spin-up karke verify karta hai: `/health` returns `200` AND `/ready` without `MODEL_VERSION` returns **`503`**!
- **`aquasecurity/trivy-action@v0.36.0`** scans OS + library CVEs (`CRITICAL,HIGH`, `ignore-unfixed: true`).

---

# PART 4 – DEEP DIVE `train.yml`: CONTINUOUS TRAINING + CML (11:30–16:00)

[SCREEN: Open `.github/workflows/train.yml` in VS Code]

Ab `train.yml` dekhte hain — yeh MLOps ko traditional software CI/CD se alag banata hai:

1. **Smart Path Triggers:** Sirf tab trigger hota hai jab `params.yaml`, `dvc.yaml`, ya `src/telco_churn/{data,features,models}/` change hon (README edit par training waste nahi hogi!).
2. **PR Safety Guard (`dvc repro train_eval`):**
   - Bohot important governance rule! Jab PR open hoti hai, `train.yml` **`dvc repro train_eval`** chalata hai — `register` stage skip karta hai! Iska matlab koi unreviewed PR kabhi production ka `@champion` alias change nahi kar sakta!
   - `workflow_dispatch` ya weekly schedule par full `dvc repro` chalta hai.
3. **CML PR Report (`iterative/setup-cml@v2.1.0`):**
   - Automatically PR thread mein comment karta hai: `dvc metrics diff main`, `docs/MODEL_CARD.md`, `confusion_matrix.png`, aur `shap.png`! Reviewer ek hi screen par dekh kar PR approve ya reject kar sakta hai!

---

# PART 5 – DEEP DIVE `release.yml` & `render.yaml`: BUILD-ONCE GHCR + RENDER (16:00–22:00)

[SCREEN: Open `.github/workflows/release.yml` and `render.yaml` in VS Code]

Ab dekhte hain humara **Build-Once, Deploy-the-Exact-Artifact** CD pipeline:

1. **Resolve Immutable `MODEL_VERSION`:**
   - Agar aapne `workflow_dispatch` mein explicit `model_version` diya (e.g., rollback ke liye `1`), toh woh use hota hai; warna `uv run python -m telco_churn.models.register --resolve-champion` current `@champion` ko explicit integer mein resolve karta hai!
2. **Build & Push Immutable GHCR Images:**
   - `ghcr.io/<owner>/telco-churn-api:<github.sha>` (+ `:v<model_version>`)
   - `ghcr.io/<owner>/telco-churn-ui:<github.sha>` (+ `:v<model_version>`)
3. **Render Blueprint (`render.yaml`):**
   - Notice kijiye `runtime: image` pointing to GHCR, `healthCheckPath: /ready` (not `/health`!), aur `sync: false` for secrets (`MODEL_VERSION`, `MLFLOW_TRACKING_URI`, `MLFLOW_TRACKING_PASSWORD`).
   - `release.yml` Render API (`PUT /v1/services/{id}/env-vars/MODEL_VERSION` + `POST /v1/services/{id}/deploys` with `imageUrl: <API_IMAGE>:<github.sha>`) se **exact same CI-built SHA image** aur **exact `MODEL_VERSION`** atomically deploy karta hai!
4. **Post-Deployment Live Smoke Test:**
   - Render free-tier cold start (~60s) ke liye retry loop chalta hai, phir live `/ready` response mein assert karta hai ki **`data["model_version"] == EXPECTED_VERSION`**, aur ek live `/predict` call verify karta hai!

---

# PART 6 – LIVE DEMO: RESOLVER CLI, WORKFLOW TESTS & GITHUB ACTIONS (22:00–25:30)

[SCREEN: PowerShell + Chrome showing GitHub Actions tab of `Santosh-Analytics-Sources/telco-churn-mlops`]

Chaliye PowerShell par local verification chalate hain:

```powershell
# 1. Resolve current @champion to explicit integer MODEL_VERSION
uv run python -m telco_churn.models.register --resolve-champion
# Output: 1

# 2. Run workflow & render.yaml contract tests
uv run pytest tests/unit/test_workflows_and_release.py -v

# 3. Run uv audit locally
uv audit --preview-features audit --ignore-until-fixed PYSEC-2026-4403 --ignore-until-fixed PYSEC-2026-4404 --ignore-until-fixed PYSEC-2026-4405 --ignore-until-fixed PYSEC-2026-4406
```

Ab Chrome mein GitHub repository ke **Actions** tab par dekhiye — humara latest `CI — Quality, Security & Container Smoke` run **100% green** hai (`quality-and-tests` + `docker-smoke-and-trivy` including Trivy!).

---

# PART 7 – ONE-CLICK ROLLBACK & RENDER FREE-TIER REALITY (25:30–28:00)

[SCREEN: Open `youtube/ep-05-cicd-cml/04_interactive_cicd_and_rollback_visualizer.html` View 2 (`2`) + `docs/RUNBOOK.md`]

[IN INTERACTIVE HTML: Click "Deploy v1", then "Promote v2", then "Emergency Rollback → model_version=1"]

Imagine kijiye `v2` deploy hone ke baad unexpected latency ya drift dikha. Rollback kaise hoga?
- **GitHub → Actions → `CD — Immutable MODEL_VERSION Release & Render Deploy` → Run workflow → `model_version: 1`!**
- Seconds mein `release.yml` Render par `MODEL_VERSION=1` restore karke smoke test verify kar deta hai!

Aur `docs/RUNBOOK.md` mein 2 practical free-tier notes yaad rakhiye:
1. **GitHub Environment "Required Reviewers"** (`environment: production`) **public repositories par 100% free** hain!
2. **Render Free Tier:** 15 minute idle par service spin down hoti hai (~45–60s cold start), aur workspace mein **750 free instance hours/month** share hote hain.

---

# PART 8 – COMMON MISTAKES & TROUBLESHOOTING (28:00–29:30)

[CAMERA: Full face -> On-screen callouts]

1. **`if: ${{ secrets.XYZ != '' }}` in GitHub Actions:** GitHub Actions step-level `if:` mein `secrets` allow nahi karta! Hamesha secret ko `env:` mein map karke shell `if [ -n "$VAR" ]` check kijiye.
2. **`render.yaml` `runtime: docker` vs `runtime: image`:** Agar CI GHCR image push kare aur Render Dockerfile se dobara build kare, toh build-once guarantee toot jaati hai — hamesha `runtime: image` use kijiye!
3. **Unreviewed PR mutating `@champion`:** PR runs mein hamesha `dvc repro train_eval` chalaiye, `register` nahi!

---

# PART 9 – 5 INTERACTIVE QUIZZES (29:30–31:00)

[CAMERA: Full face + Quiz cards]

1. **PR runs par `train.yml` `dvc repro` ke bajaye `dvc repro train_eval` kyun chalata hai?**
   - Taaki unreviewed PR kabhi `register` run karke production `@champion` alias na badal sake!
2. **`uv audit` mein `--ignore-until-fixed` normal `--ignore` se kaise better hai?**
   - Jis din upstream fix release hota hai, `--ignore-until-fixed` automatically CI fail karke aapko upgrade karne ki yaad dilata hai!
3. **`render.yaml` mein `healthCheckPath` `/health` ke bajaye `/ready` kyun set kiya?**
   - Taaki Render us container par traffic na bheje jismein pinned `MODEL_VERSION` load hone mein fail ho gaya ho!
4. **GitHub Actions mein `workflow_dispatch` `model_version` input rollback ko kaise simplify karta hai?**
   - Bina code revert kiye aap previous approved integer (e.g., `1`) pass karke turant rollback kar sakte hain!
5. **`release.yml` post-deploy smoke test mein `/ready` response par kya assert karta hai?**
   - Ki live deployed `model_version` exact `EXPECTED_VERSION` se match karta hai!

---

# PART 10 – PRACTICAL ASSIGNMENTS (31:00–32:00)

[SCREEN: Show `youtube/ep-05-cicd-cml/03_ASSIGNMENTS_AND_SOLUTIONS.md`]

3 hands-on challenges in `youtube/ep-05-cicd-cml/03_ASSIGNMENTS_AND_SOLUTIONS.md` (hints + separate solutions):
1. `test_workflows_and_release.py` mein ek assertion add kijiye jo verify kare ki `ci.yml` mein `trivy-action` `severity: CRITICAL,HIGH` set karta hai.
2. Apne forked repo mein `.env.example` dekh kar GitHub Secrets checklist complete kijiye aur `production` Environment mein khud ko Required Reviewer add kijiye.
3. Local PowerShell par `--resolve-champion` chalaiye aur verify kijiye ki woh integer `1` print karta hai.

---

# PART 11 – SUMMARY & EPISODE 6 GRAND FINALE TEASER (32:00–33:30)

[CAMERA: Full face camera]

Aaj humne **Zone 5 (`ep-05-cicd-cml`)** master kiya:
- Least-privilege `ci.yml` (`ruff`, `mypy`, `uv audit`, `pytest`, Docker smoke, Trivy),
- PR-safe `train.yml` (`dvc repro train_eval` + CML reports),
- Build-once `release.yml` + `render.yaml` (`MODEL_VERSION` + GHCR SHA + live `/ready` smoke test + one-click rollback)!

**Agle aur Grand Finale Episode (Episode 6 – `ep-06-drift-loop`)** mein hum **Deployment ke BAAD kya hota hai** solve karenge — **3-Tier Evidently AI Monitoring** (`drift_share=0.30` on 9 input features + separate prediction drift + delayed-label Recall drop) aur `trigger_retrain.py` jo GitHub Issue / CT loop ko close karta hai!

Video ko **Like** kijiye, Quiz score **comment** kijiye, aur **Santosh Analytics** ko subscribe kar lijiye. Milte hain Episode 6 mein — **Happy Learning!**
