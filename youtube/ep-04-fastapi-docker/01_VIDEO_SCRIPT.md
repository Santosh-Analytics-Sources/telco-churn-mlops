# Episode 4: Build an End-to-End MLOps Project | FastAPI (Fail-Closed), Streamlit 9-Field UI & Multi-Stage Docker

**Series:** End-to-End Telco Churn MLOps  
**Channel:** Santosh Analytics  
**Episode:** 04 – Model Serving, Streamlit UI & Docker Compose (`ep-04-fastapi-docker`)  
**Target duration:** 36–41 minutes  
**🤔 Kyun? boxes:** Har major step ke baad ek short "why" explanation (blockquote). Video lamba lage toh har box self-contained hai — shorten ya skip kar sakte hain. *(Part timestamps neeche purane hain; recording ke baad update kijiye.)*  
**Language:** Hinglish (English technical terminology)  
**Audience:** Data Analysts, Data Scientists, ML Engineers and aspiring MLOps Engineers  
**Production Setup:** Windows 11 · OBS Studio · DaVinci Resolve Free · Kreo Owl 4K Pro · Hollyland Lark A1

---

# PART 1 – INTRODUCTION & HOOK (0:00–2:30)

[VISUAL: Quick montage — FastAPI `/ready` returning red `503` without `MODEL_VERSION`, flipping to green `200` with `MODEL_VERSION=1`, Streamlit Risk Gauge jumping to `88.6% HIGH` with local SHAP bars, and Docker Compose spinning up API + UI.]

**VOICEOVER:**

Namaste dosto! Welcome back to **Santosh Analytics** aur humari **Telco Churn MLOps** series ke **Episode 4** mein!

Episode 3 mein humne Optuna-tuned LightGBM train kiya aur MLflow Registry mein **`telco-churn-classifier v1`** ko **`@champion`** promote kar diya.

Lekin ek real production sawaal:

Aapka business stakeholder ya frontend developer `mlflow.db` nahi khol sakta — unhe chahiye ek **fast, typed REST API** aur ek **interactive web UI**!

Aur yahin 90% beginner tutorials 3 dangerous shortcuts lete hain:
1. FastAPI ke andar `GET /train` endpoint bana dete hain (production server hang ho jaata hai!).
2. Model load fail hone par silently dummy/stub predictions return kar dete hain (customer ko galat scores milte rehte hain!).
3. Raw customer PII aur feature payloads ko local disk par log kar dete hain!

Aaj ke Episode 4 mein hum **zero shortcuts** ke saath production serving stack build karenge:

1. **Fail-Closed FastAPI (`src/telco_churn/api/`):** Exact pinned `MODEL_VERSION`, **no `GET /train`**, **no silent stub fallback** (`/ready` returns `503`), bounded `/predict/batch` (10 MB / 5,000 rows), local SHAP drivers, aur safe **stdout JSON** logging (`structlog`).
2. **Streamlit 9-Field UI (`app/demo_ui.py`):** Tab 1 Risk Gauge (all 9 features + explicit `TotalCharges` estimation toggle + SHAP bars) & Tab 2 Batch CSV Scoring.
3. **Multi-Stage Non-Root `uv` Dockerfiles & Docker Compose:** Slim, Trivy-hardened containers running as `appuser`!

[VISUAL: Display Episode 4 Title Card]

**Episode 4: FastAPI, Streamlit & Multi-Stage Docker – Let's build it!**

---

# PART 2 – SERVING ARCHITECTURE & FAIL-CLOSED DESIGN (2:30–6:00)

[SCREEN: Open `youtube/ep-04-fastapi-docker/04_interactive_serving_and_docker_visualizer.html` View 1 (`1`)]

Sabse pehle samajhte hain ki humara serving architecture kaam kaise karta hai.

[IN INTERACTIVE HTML: Toggle `MODEL_VERSION = Unset`, click `GET /health` (200) and `GET /ready` (503), then switch `MODEL_VERSION = 1` and click `POST /predict` (200) + `Invalid Contract` (422) + `GET /train` (404)]

Dekhiye 4 critical production contracts:
1. **`/health` vs `/ready`:** `/health` liveness probe hai (container zinda hai → `200`). `/ready` readiness probe hai — agar pinned `MODEL_VERSION` load nahi hua toh **`503 Service Unavailable`**! Render ya load balancer kabhi broken instance par traffic route nahi karega.
2. **Immutable `MODEL_VERSION` + App Lineage:** `/ready` sirf `"ready"` nahi bolta — woh exact `model_version`, `threshold`, `app_version`, aur `git_sha` return karta hai!
3. **Strict 9-Feature Validation:** Agar client `Contract: "Weekly"` ya extra unknown field `gender: "Female"` bheje, toh Pydantic immediately crisp **`422 Unprocessable Entity`** return karta hai.
4. **Safe Stdout JSON Logging:** `structlog` sirf operational metadata (`request_id`, `model_version`, `churn_probability`, `risk_band`, `latency_ms`) stdout par print karta hai — **zero raw customer PII**!

> **🤔 Kyun API, model seedha app mein kyun nahi?**
> - API ek "darwaza" hai: website, mobile app, CRM ya Excel — koi bhi HTTP se score le sakta hai, bina Python ya `mlflow.db` ke. Model ek jagah rehta hai, use sab karte hain.
> - **Kyun FastAPI?** Ye Pydantic par bana hai — toh Episode 1 ka `CustomerFeatures` contract *bina extra code* ke input validation ban jaata hai. Upar se free interactive docs (`/docs`) milte hain.
>
> **🤔 Kyun "fail-closed" (`503`)?**
> - **Galat answer, koi answer na hone se zyada bura hai.** Agar model load fail ho aur server dummy score (jaise hamesha `0.5`) de, toh business galat customers ko offers bhejta rahega aur kisi ko pata bhi nahi chalega. `503` turant shor machata hai — aur Render broken server par traffic bhejta hi nahi.
> - **Kyun `/health` aur `/ready` alag?** `/health` = "process zinda hai" (restart ki zaroorat nahi). `/ready` = "model load hai, traffic bhejo". Ek server zinda ho sakta hai lekin ready nahi — dono ka matlab alag hai.
>
> **🤔 Kyun koi `/train` endpoint nahi?** Training minutes leti hai aur bohot CPU khaati hai. API par chalaoge toh us dauraan saare users ke predictions slow ya band. Training ki jagah DVC + GitHub Actions hai (Episode 5), with review.

---

# PART 3 – CODE WALKTHROUGH: CONTRACTS, PREDICTOR & APP (6:00–12:30)

[SCREEN: VS Code at 125% zoom — open `prediction.py`, `logging.py`, `predictor.py`, and `app.py`]

Chaliye charon concise modules dekhte hain (~80–150 lines each):

1. **`src/telco_churn/contracts/prediction.py`:**
   - `assign_risk_band(prob)`: `LOW (< 0.30)`, `MEDIUM (0.30–0.60)`, `HIGH (>= 0.60)`.
   - `PredictionResponse`: `churn_probability`, `predicted_churn`, `risk_band`, `model_version`, `threshold`, `top_drivers`, `request_id`, `timestamp_utc`.
   - `ReadyResponse`: `status`, `model_version`, `threshold`, `app_version`, `git_sha`.
2. **`src/telco_churn/api/logging.py`:**
   - `structlog` JSONRenderer to `sys.stdout` — ephemeral Render disks par bhi 100% safe!
3. **`src/telco_churn/api/predictor.py`:**
   - `load_pinned_model()` exact `telco-churn-classifier` version `<MODEL_VERSION>` load karta hai aur MLflow version tag se persisted OOF `threshold` (`0.5124`) padhta hai.
   - Chhota sa helper `_model_uri()`: local MLflow model files ka *poora Windows path* (`D:/...`) yaad rakhta hai, jo Docker container ke andar exist hi nahi karta. Isliye agar model files `./mlruns` mein mil jaayein (laptop par bhi, aur container mein bhi jahan `mlruns/` mount hota hai), toh wahan se load hota hai; warna normal registry address (jaise DagsHub).
   - `shap.TreeExplainer` se har customer ke liye top 5 local SHAP drivers compute karta hai!
4. **`src/telco_churn/api/app.py`:**
   - Lifespan startup par model load hota hai.
   - `POST /predict/batch` ek sync `def` handler hai (taaki pandas/sklearn async event loop block na kare!) aur `file.file.read(max_bytes + 1)` use karta hai — matlab agar koi 500 MB ki file upload kare toh server OOM hone se pehle hi 10 MB par reject (`422`) kar deta hai!

> **🤔 Kyun ye design choices?**
> - **Kyun model *startup* par load (lifespan), har request par nahi?** Model load hone mein kuch seconds lagte hain. Har request par load karte toh har prediction slow. Ek baar load, hazaar baar use.
> - **Kyun `MODEL_VERSION` env var?** Code badle bina version badal sakte ho — aur Episode 5 mein CD pipeline bas ye ek variable set karke deploy aur rollback karti hai.
> - **Kyun threshold ke saath risk bands bhi?** Threshold ek Yes/No decision deta hai. Lekin retention team ko *priority* chahiye — pehle HIGH waalon ko call karo, phir MEDIUM. Bands wahi kaam karte hain.
> - **Kyun local SHAP drivers response mein?** Call-center agent customer se baat karte waqt bol sake: "Aapka month-to-month plan hai, chaliye 1-year plan offer karte hain" — sirf ek number se ye baat nahi ho sakti.
> - **Kyun logs stdout par aur JSON mein?** Containers ki disk temporary hoti hai — restart par files gayab. Docker aur Render stdout khud collect karte hain. JSON format search aur filter karne mein easy hai. Aur raw customer data kabhi log nahi hota — privacy.
> - **Kyun batch limits (10 MB, 5,000 rows)?** Bina limit ke ek badi file poora server ka RAM kha sakti hai aur baaki sab users ke liye API gir jaati.

---

# PART 4 – CAMERA DEMO 1: FAIL-CLOSED `503` vs LIVE `MODEL_VERSION=1` (12:30–18:00)

[SCREEN: Windows Terminal (PowerShell) + Browser at `http://localhost:8000/docs`]

Chaliye **Camera Acceptance Test #1** live dekhte hain!

Pehle API ko **bina `MODEL_VERSION`** start karte hain:

```powershell
Remove-Item Env:MODEL_VERSION -ErrorAction SilentlyContinue
uv run uvicorn telco_churn.api.app:app --host 127.0.0.1 --port 8000
```

Doosre PowerShell tab mein `/health` aur `/ready` hit karte hain:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
# Output: status = ok

try { Invoke-RestMethod http://127.0.0.1:8000/ready } catch { $_.Exception.Response.StatusCode.value__ }
# Output: 503  (Fail-closed! Zero silent stub!)
```

Ab pehle terminal mein `Ctrl+C` dabaiye aur **`MODEL_VERSION=1`** ke saath API start kijiye:

```powershell
$env:MODEL_VERSION = "1"
uv run uvicorn telco_churn.api.app:app --host 127.0.0.1 --port 8000
```

Ab `/ready` aur ek high-risk customer par `/predict` test karte hain:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/ready

$body = @{
  tenure = 2; MonthlyCharges = 95.0; TotalCharges = 190.0
  Contract = "Month-to-month"; InternetService = "Fiber optic"
  OnlineSecurity = "No"; TechSupport = "No"
  PaymentMethod = "Electronic check"; PaperlessBilling = "Yes"
} | ConvertTo-Json

Invoke-RestMethod -Method Post -Uri http://127.0.0.1:8000/predict -ContentType "application/json" -Body $body
```

[SCREEN: Point out both response JSON (`churn_probability: 0.8857`, `risk_band: HIGH`, local SHAP `top_drivers`) AND the clean JSON stdout log in the Uvicorn terminal with ZERO raw features!]

Ab browser mein `http://127.0.0.1:8000/docs` (Swagger UI) open karke invalid `Contract: "Weekly"` bhej kar crisp **`422`** error bhi dikhaiye!

---

# PART 5 – CAMERA DEMO 2: STREAMLIT 9-FIELD UI & BATCH CSV (18:00–22:30)

[SCREEN: PowerShell + Chrome showing Streamlit at `http://localhost:8501`]

API chalte rehne dijiye! Doosre PowerShell terminal mein Streamlit UI start karte hain:

```powershell
uv run streamlit run app/demo_ui.py --server.port 8501
```

Browser mein `http://localhost:8501` dekhiye:
1. **Left Sidebar (All 9 Features):**
   - `Contract`, `tenure`, `MonthlyCharges`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `PaperlessBilling`.
   - **Explicit `TotalCharges` Toggle:** Checkbox *"Estimate `TotalCharges` (`tenure x MonthlyCharges`)"* clearly caption ke saath batata hai ki yeh approximation hai; uncheck karte hi aap **Actual Historical `TotalCharges`** enter kar sakte hain!
2. **Tab 1 — Single Customer Risk Gauge:**
   - *"Score Customer"* click karte hi Plotly Gauge (`0–100%`) + `HIGH` risk band + Model `v1` + **Top Local SHAP Drivers** horizontal bar chart + Raw JSON expander!
3. **Tab 2 — Batch CSV Scoring:**
   - Ek sample CSV upload kijiye → API `POST /predict/batch` score karta hai → KPI summary (`Customers Scored`, `Predicted Churn`, `High-Risk Share`) + preview table + **Download Scored CSV** button!

> **🤔 Kyun Streamlit, aur woh API ko call kyun karta hai?**
> - **Kyun Streamlit?** Sirf Python mein ek usable web UI — HTML/JavaScript seekhe bina. Data team ke liye perfect demo tool.
> - **Kyun UI khud model load nahi karta?** Agar UI aur API dono model load karein, toh do jagah logic, do jagah bugs, aur kabhi dono alag versions chala rahe honge. UI sirf ek "form" hai; saari validation aur scoring API karta hai — **ek source of truth**.
> - **Kyun dropdowns `ALLOWED_CATEGORIES` se?** Wahi Episode 1 wala contract — UI kabhi aisi value bhej hi nahi sakta jo model ne dekhi na ho.
> - **Kyun `TotalCharges` estimate toggle?** Asli billing history har user ko yaad nahi hoti, toh estimate convenience hai — lekin hum saaf likhte hain ki yeh *approximation* hai, aur asli value daalne ka option dete hain. Honest UI.

---

# PART 6 – MULTI-STAGE NON-ROOT DOCKER & DOCKER COMPOSE (22:30–27:00)

[SCREEN: Open `youtube/ep-04-fastapi-docker/04_interactive_serving_and_docker_visualizer.html` View 2 (`2`), then open `docker/Dockerfile.api` and `docker/docker-compose.yml`]

Ab humare API aur UI ko containers mein package karte hain!

`docker/Dockerfile.api` mein 4 production best practices dekhiye:
1. **Multi-Stage Build:** Stage 1 (`builder`) mein `python:3.12-slim-bookworm` + `COPY --from=ghcr.io/astral-sh/uv:0.11.6 /uv /uvx /bin/` se `uv sync --frozen --no-dev` chalta hai. Stage 2 (`runtime`) mein sirf `.venv` aur app code copy hota hai!
2. **Trivy Security Hardening:** `apt-get upgrade -y` Debian OS CVEs patch karta hai aur unused system `pip` remove kar diya jaata hai.
3. **Non-Root User (`USER appuser`):** Container kabhi `root` user par nahi chalta!
4. **`.dockerignore`:** `.git/`, `.venv/`, `data/`, `tests/` image build context se excluded hain.

Docker Desktop chal raha ho toh local full stack ek command mein start hota hai:

```powershell
docker compose -f docker/docker-compose.yml up --build
```

> **🤔 Kyun Docker, aur Dockerfile mein ye sab kyun?**
> - **Kyun Docker?** "Mere laptop par toh chal raha tha!" problem ka ilaaj. Container ke andar Python version, libraries, OS packages — sab fixed. Jo aapke laptop par chala, wahi exact cheez Render par chalegi.
> - **Kyun multi-stage?** Builder stage mein installation tools chahiye, runtime mein nahi. Sirf ready `.venv` aage copy karne se image chhoti aur kam attack surface wali banti hai.
> - **Kyun `uv sync --frozen`?** Lockfile se exact versions install — aur agar lockfile purani ho toh build *fail* ho jaata hai, chupchaap naye versions install nahi karta.
> - **Kyun pehle sirf `pyproject.toml` + `uv.lock` copy, code baad mein?** Docker har step cache karta hai. Code badla lekin dependencies nahi, toh lamba install step cache se aata hai — rebuild seconds mein.
> - **Kyun `UV_HTTP_TIMEOUT=300`?** Slow internet par bade packages download karte waqt default 30-second timeout fail ho jaata tha — 5 minute dene se build reliable ho gaya.
> - **Kyun non-root `appuser`?** Agar koi app mein security bug dhoondh le, toh bhi use container ke andar admin (root) power nahi milti.
> - **Kyun `mlflow.db` aur `mlruns/` mount (volume)?** Model image ke andar "bake" nahi kiya — image sirf code hai, model bahar se aata hai. Isliye naya model deploy karne ke liye image dobara build nahi karni padti, bas `MODEL_VERSION` badlo.
> - **Kyun UI `depends_on: service_healthy`?** UI tab start hota hai jab API ka health check pass ho jaaye — warna UI khulte hi "API not reachable" error dikhata.

---

# PART 7 – AUTOMATED API CONTRACT TESTS (27:00–29:00)

[SCREEN: PowerShell]

Chaliye apne Episode 4 automated tests chalate hain:

```powershell
uv run pytest tests/unit/test_prediction_contract.py tests/integration/test_api_contract.py -v
```

Dekhiye ye tests automatically verify karte hain:
- Risk band boundaries (`<0.30` LOW, `<0.60` MEDIUM, `>=0.60` HIGH),
- `/ready` returns `503` without model & `/train` returns `404`,
- Valid 9-field `/predict` returns `200`, bad category returns `422`,
- `/predict/batch` scores valid CSV and returns `422` on missing columns or exceeding `max_batch_rows`!

---

# PART 8 – COMMON MISTAKES & WINDOWS 11 TROUBLESHOOTING (29:00–30:30)

[CAMERA: Full face -> On-screen callouts]

1. **PowerShell env var syntax:** Linux/Mac ka `MODEL_VERSION=1 uvicorn ...` PowerShell mein nahi chalta — Windows PowerShell mein `$env:MODEL_VERSION = "1"` alag line par set kijiye!
2. **Streamlit cannot reach API:** Check kijiye ki FastAPI `http://localhost:8000` par chal raha hai (Docker Compose ke andar `API_BASE_URL=http://api:8000` automatically set hai).
3. **`/ready` returns `503`:** Ya toh `MODEL_VERSION` set nahi hai, ya `mlflow.db` mein woh version exist nahi karta! Episode 3 ka `dvc repro` run karke `v1` register kijiye.
4. **`docker compose up` par "port is already allocated":** Aapke laptop par koi aur program pehle se port `8000` use kar raha hai. Ya toh use band kijiye, ya `docker/docker-compose.yml` mein `"8000:8000"` ko `"8001:8000"` kar dijiye aur `http://localhost:8001` kholiye.
5. **Docker build mein download timeout:** Slow internet par bade packages ke liye humne Dockerfiles mein `UV_HTTP_TIMEOUT=300` set kiya hai. Phir bhi fail ho toh bas build dobara chalaiye — pehle download hue layers cache se aayenge.

---

# PART 9 – 5 INTERACTIVE QUIZZES (30:30–32:00)

[CAMERA: Full face + Quiz cards]

Comment mein apna score out of 5 zaroor likhiye!

1. **Agar `MODEL_VERSION` env var set nahi hai, toh `/health` aur `/ready` kya status codes return karte hain?**
   - `/health` → `200` (process alive), `/ready` → `503` (not ready to serve traffic!).
2. **Humne FastAPI mein `GET /train` endpoint kyun nahi banaya?**
   - Training heavy compute task hai jo DVC + GitHub Actions CT + human approval ke through chalna chahiye, inference server par nahi!
3. **`/predict/batch` ko `async def` ke bajaye sync `def` + `file.file.read(max_bytes + 1)` kyun banaya?**
   - Taaki heavy pandas/sklearn CPU work event loop block na kare aur oversized uploads RAM bharne se pehle hi reject ho jaayein!
4. **FastAPI `structlog` logs mein raw customer features kyun nahi print kiye jaate?**
   - Customer PII privacy aur ephemeral container disks (jaise Render free tier) ke liye — sirf metadata stdout JSON par log hota hai!
5. **Docker mein `USER appuser` (non-root) use karne ka kya benefit hai?**
   - Security! Container breakout hone par attacker ko host/container root privileges nahi milte.

---

# PART 10 – PRACTICAL ASSIGNMENTS (32:00–33:00)

[SCREEN: Show `youtube/ep-04-fastapi-docker/03_ASSIGNMENTS_AND_SOLUTIONS.md`]

Repo ke `youtube/ep-04-fastapi-docker/03_ASSIGNMENTS_AND_SOLUTIONS.md` mein 3 hands-on challenges hain (hints + solutions ke saath):
1. `test_api_contract.py` mein ek test add kijiye jo prove kare ki `POST /predict` mein extra unknown field (`"gender": "Male"`) bhejne par `422` milta hai.
2. Ek 5-row sample CSV banaiye aur PowerShell `curl.exe` se `POST /predict/batch` hit karke `scored_out.csv` save kijiye.
3. `assign_risk_band()` ko custom `low_max=0.25, medium_max=0.55` ke saath test kijiye.

---

# PART 11 – SUMMARY & EPISODE 5 TEASER (33:00–34:30)

[CAMERA: Full face camera]

Aaj humne **Zone 4 (`ep-04-fastapi-docker`)** complete kiya:
- Fail-closed FastAPI pinned to immutable `MODEL_VERSION=1` with local SHAP drivers, bounded batch CSV, and safe stdout JSON logs,
- Streamlit 9-field Risk Gauge & Batch CSV UI,
- Trivy-hardened multi-stage non-root `uv` Dockerfiles & Docker Compose!

**Agle Episode (Episode 5 – `ep-05-cicd-cml`)** mein hum poore project ko **3-Workflow GitHub Actions CI / CT / CD** se automate karenge — `uv audit` + Trivy CVE scanning, CML automated PR experiment reports, GHCR immutable SHA images, aur Render Cloud deployment + live rollback!

Video ko **Like** kijiye, Quiz score **comment** kijiye, aur **Santosh Analytics** ko subscribe kar lijiye. Milte hain Episode 5 mein — **Happy Learning!**
