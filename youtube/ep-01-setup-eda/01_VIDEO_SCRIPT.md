# Episode 1: Build an End-to-End MLOps Project | Setup, Data Ingestion, Validation & EDA

**Series:** End-to-End Telco Churn MLOps  
**Channel:** Santosh Analytics  
**Episode:** 01 – Setup, Contracts, Data Validation & EDA (`ep-01-setup-eda`)  
**Target duration:** 30–35 minutes  
**Language:** Hinglish (English technical terminology)  
**Audience:** Data Analysts, Data Scientists, ML Engineers and aspiring MLOps Engineers  
**Production Setup:** Windows 11 · OBS Studio · DaVinci Resolve Free · Kreo Owl 4K Pro · Hollyland Lark A1

---

# PART 1 – INTRODUCTION & HOOK (0:00–2:00)

[VISUAL: Show the final Streamlit application, FastAPI Swagger UI, MLflow dashboard, GitHub Actions green CI, and Evidently drift report. Quick transitions.]

**VOICEOVER:**

Imagine karo aapne ek machine learning model develop kiya.

Model ki accuracy bhi achhi hai. Testing bhi complete ho gayi.

Lekin ab problem ye hai:

- Model ko production mein kaise deploy karoge?
- Agar training data change ho gaya toh?
- Agar model ki performance degrade hone lagi toh?
- Agar aapko previous model version restore karna hai toh?
- Aur sabse important, aap ensure kaise karoge ki training aur production mein same preprocessing logic use ho raha hai?

Ye sab problems solve karne ke liye humein sirf Machine Learning nahi, balki **MLOps** ki zaroorat hoti hai.

Is six-part series mein hum scratch se ek complete **Telco Customer Churn MLOps** project build karenge.

Aur ye sirf ek notebook-based machine learning project nahi hoga.

Hum data ingestion se lekar data validation, model training, experiment tracking, API development, Docker, CI/CD, cloud deployment aur 3-tier monitoring tak complete lifecycle implement karenge.

Aur best part?

Humara entire project aapke **Windows 11 laptop CPU** par run kar sakta hai. GPU ki requirement nahi hai.

[VISUAL: Display project title]

**End-to-End Telco Churn MLOps – Let's build it!**

---

# PART 2 – BUSINESS PROBLEM (2:00–4:00)

[CAMERA: Full face camera (Kreo Owl 4K Pro)]

Sabse pehle samajhte hain ki hum solve kya kar rahe hain.

Suppose karo ek telecom company hai jiske paas thousands of customers hain.

Kuch customers company ki services continue karte hain, aur kuch customers apna subscription cancel kar dete hain.

Is process ko hum **Customer Churn** kehte hain.

Ab company ke liye problem ye hai ki customers ke churn hone ke baad action lena generally late ho jaata hai.

Company chahti hai ki available customer information ke basis par identify kiya ja sake ki kaunse customers churned category mein hain aur kaunse customers retain hue hain.

For example, ek customer ke paas:
- Month-to-month contract hai.
- Monthly charges high hain.
- Fiber optic internet active hai, bina OnlineSecurity aur TechSupport ke.
- Tenure relatively low hai.

Humara machine learning model available customer attributes ke basis par churn risk scores generate karega.

[VISUAL: Show two customer cards]

**Customer A (Low Risk):**
- Two-year contract
- High tenure (60 months)
- Lower monthly charges ($45)

**Customer B (High Risk):**
- Month-to-month contract
- Low tenure (3 months)
- Higher monthly charges ($89.50)

Important honesty note: Hum **IBM Telco Customer Churn** dataset ka **static historical snapshot** (~7,043 rows) use kar rahe hain.

Isliye hum is project ko chronological "next-month forecasting" system claim nahi karenge. Hum historical customer attributes ke basis par held-out churn classification build kar rahe hain. Genuine future forecasting ke liye observation timestamps, feature windows aur temporal splits chahiye hote hain.

**Our objective is to build a reproducible and production-oriented machine learning system, not just achieve a high accuracy score.**

---

# PART 3 – WHAT ARE WE BUILDING? (4:00–7:00)

[SCREEN: Open `youtube/ep-01-setup-eda/04_interactive_architecture_diagram.html` in Chrome full screen (press `H` for clean OBS mode, then step through keys `1` to `6`)]

Ab ek baar complete architecture dekh lete hain.

Is diagram mein humne poore MLOps lifecycle ko **six zones** mein divide kiya hai — har zone mein uske exact tools aur logos dikh rahe hain!

### Zone 1 – Foundations, Config & Data Quality (`ep-01-setup-eda`)
[PRESS `1`]
Yahan hum:
- IBM Telco dataset ingest karenge (sole DVC owner).
- Split Pandera data validation perform karenge.
- Data cleaning aur post-clean strict gate run karenge.
- Locked 80/20 split aur train-only EDA generate karenge.

Tools: **Python, uv, Pydantic, Pandera, Plotly**

### Zone 2 – DVC Pipeline & Features (`ep-02-dvc-features`)
[PRESS `2`]
Is stage mein hum:
- DVC DAG (`dvc.yaml` + `dvc.lock`) se pipeline caching implement karenge.
- `ColumnTransformer` feature pipeline build karenge jo strictly CV folds ke andar fit hoga.

Tools: **DVC, DagsHub, Scikit-learn, Parquet**

### Zone 3 – Tuning, MLflow & Registry (`ep-03-optuna-mlflow`)
[PRESS `3`]
Is stage mein hum:
- `DummyClassifier` (~73.5% accuracy trap) → `LogisticRegression` → Optuna-tuned `LightGBM` compare karenge.
- Out-of-fold (OOF) threshold policy, Brier calibration, SHAP explainability, aur MLflow `@champion` / `@challenger` promotion gate implement karenge.

Tools: **Optuna, LightGBM, SHAP, MLflow**

### Zone 4 – Serving, UI & Docker (`ep-04-fastapi-docker`)
[PRESS `4`]
Trained `@champion` model ko immutable integer `MODEL_VERSION` ke saath serve karenge — bina kisi silent stub fallback ke!

Tools: **FastAPI, Streamlit, Docker, Structlog**

### Zone 5 – CI / CT / CD Automation (`ep-05-cicd-cml`)
[PRESS `5`]
Automated quality checks (`ruff`, `mypy`, `uv audit`, `pytest`, Trivy), Continuous Training with CML PR reports, aur GHCR SHA deployment to Render!

Tools: **GitHub Actions, CML, Trivy, GHCR, Render**

### Zone 6 – 3-Tier Drift & Retrain Loop (`ep-06-drift-loop`)
[PRESS `6`]
Input data drift (`drift_share=0.30`), separate prediction drift, delayed-label Recall drop monitoring, aur governed GitHub Issue / CT trigger!

Tools: **Evidently AI, Python, GitHub Issues**

[PRESS `0` to zoom back out to All Zones]

Toh ye hai humara complete MLOps ecosystem.

Aaj ke **Episode 1** mein hum **Zone 1** complete karenge!

---

# PART 4 – TECHNOLOGY STACK & WHY WE USE IT (7:00–9:00)

[SCREEN: Keep Architecture Diagram on Zone 1 (`1`) or show Tool Logos]

Ab ek important question.

Hum itne saare tools kyun use kar rahe hain? Kya sirf Python aur Scikit-learn se project complete nahi ho sakta?

Bilkul ho sakta hai. Lekin humara objective sirf model banana nahi hai — hum **production-oriented ML engineering** seekhna chahte hain.

Har tool ki ek single clear responsibility hai:

- **uv:** Ultra-fast Python dependency & lockfile management (`uv.lock`).
- **Pydantic v2:** Strict configuration aur 9-feature serving contract validation.
- **Pandera:** Pandas DataFrame schema aur business-rule validation.
- **DVC:** Data aur ML pipeline stages ko version aur cache karne ke liye.
- **MLflow:** Experiments, metrics, SHAP plots aur `@champion` registry ke liye.
- **FastAPI + Streamlit:** Typed inference API aur interactive 9-field risk UI ke liye.
- **Docker + GitHub Actions:** Reproducible containers aur CI/CT/CD automation ke liye.
- **Evidently AI:** 3-tier data, prediction aur delayed-label drift monitoring ke liye.

Aur hum unnecessary complexity add nahi kar rahe — is v1.1 project mein **Kubernetes, Prometheus/Grafana, ya MongoDB** nahi hai, taaki aap apne Windows laptop par poora system samajh aur chala sakein.

---

# PART 5 – WINDOWS 11 ENVIRONMENT SETUP (9:00–12:00)

[SCREEN: Open Windows Terminal (PowerShell) with PiP face in bottom-right]

Chaliye ab practically Windows 11 par project setup karte hain.

Prerequisites: **Git** aur **uv** (uv khud Python 3.12 manage kar leta hai!).

Agar aapke system mein `uv` installed nahi hai, toh PowerShell mein ye single official command run kijiye:

```powershell
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
```

Terminal restart karke verify kijiye:

```powershell
uv --version
git --version
```

Ab repository clone karte hain aur `uv sync` chalate hain:

```powershell
git clone https://github.com/Santosh-Analytics-Sources/telco-churn-mlops.git
cd telco-churn-mlops
uv sync
```

Yahan `uv.lock` file sabse important hai. Ye ensure karti hai ki Windows 11 laptop ho ya GitHub Actions ka Ubuntu runner, exact same dependency versions install hon.

Ek baar verify karte hain:

```powershell
uv run python --version
```

*(Note: Agar aapke paas `just` installed hai toh `just --list` se saare shortcuts dikhenge; bina `just` ke bhi har `uv run ...` command directly chalti hai!)*

---

# PART 6 – PROJECT STRUCTURE (12:00–14:00)

[SCREEN: Expand VS Code Explorer at 125% zoom]

Ab clean `src`-layout project structure dekhte hain:

- **`configs/settings.py`** — Strict Pydantic v2 config & environment validator.
- **`src/telco_churn/`** — Main Python package:
  - `contracts/` — Canonical 9-feature & prediction schemas.
  - `data/` — `ingest.py`, `validate.py`, `clean.py`, `split.py`, `eda.py`.
  - `features/` — `ColumnTransformer` builder (Episode 2).
  - `models/` — Optuna tuning, OOF threshold, SHAP, MLflow register (Episode 3).
  - `api/` — FastAPI + safe JSON stdout logging (Episode 4).
  - `monitoring/` — 3-tier Evidently drift + CT trigger (Episode 6).
- **`app/demo_ui.py`** — Streamlit 9-field Risk Gauge & Batch CSV UI.
- **`tests/`** — Unit, contract, and integration tests.
- **`docs/`** — `ARCHITECTURE.md`, `MODEL_CARD.md`, `RUNBOOK.md`, `DEMO_SCRIPT.md`.
- **`.github/workflows/`** — `ci.yml`, `train.yml`, `release.yml`.
- **Root files:** `pyproject.toml`, `uv.lock`, `params.yaml`, `dvc.yaml`, `render.yaml`, `justfile`.

Ek golden rule: Reusable logic hamesha `src/` modules mein rahega, notebooks mein tightly coupled nahi.

---

# PART 7 – CONFIGURATION & 9-FEATURE CONTRACTS (14:00–18:00)

[SCREEN: Open `params.yaml`, then `configs/settings.py`, then `src/telco_churn/contracts/features.py`]

Suppose karo kal humein Optuna trials 25 se 50 karne hain ya `drift_share_threshold` adjust karna hai. Kya humein Python code edit karna chahiye? **Nahi!**

Isliye saare configurable parameters **`params.yaml`** mein hain. Notice kijiye: humne koi static `classification_threshold: 0.50` hardcode nahi kiya — balki **OOF threshold policy** (`target_recall: 0.65`, `min_precision: 0.45`) define ki hai.

Ab **`configs/settings.py`** dekhiye. Yahan `_StrictModel` mein `extra="forbid"` laga hai. Agar koi developer `params.yaml` mein typo kar de ya galti se `classification_threshold: 0.50` daal de, toh Pydantic immediately `ValidationError` raise karke pipeline rok dega!

Ab **`src/telco_churn/contracts/features.py`** dekhiye — humara **Canonical 9-Feature Contract**:
- **Numeric (3):** `tenure`, `MonthlyCharges`, `TotalCharges`
- **Categorical (6):** `Contract`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `PaperlessBilling`

Training, FastAPI aur Streamlit teeno isi exact contract ko share karte hain — zero train-serve skew!

---

# PART 8 – DATA INGESTION (18:00–21:00)

[SCREEN: PowerShell terminal]

Ab IBM Telco Customer Churn dataset ingest karte hain:

```powershell
uv run python -m telco_churn.data.ingest
```

Verified output:
```text
[ingest] Saved data\raw\telco_churn.csv (7,043 rows x 21 cols, sha256=16320c9c1ec7)
```

Notice kijiye:
1. Required columns verify hone ke baad hi atomic write hota hai.
2. `dvc.yaml` mein `ingest` stage hi `data/raw/telco_churn.csv` ka **sole DVC owner** hai — koi overlapping `data/raw.dvc` nahi!

Ab raw dataset ko directly model mein nahi bhejenge — pehle aata hai **Pandera Validation**!

---

# PART 9 – SPLIT PANDERA DATA VALIDATION (21:00–25:00)

[SCREEN: PowerShell terminal — Zoom into error output!]

Sabse pehle hum raw CSV par **strict mode** chalate hain:

```powershell
uv run python -m telco_churn.data.validate --mode strict
```

**BOOM! Dekhiye screen par:**
```text
[validate:strict] FAILED on data\raw\telco_churn.csv!
      column                   check failure_case
TotalCharges coerce_dtype('float64')
...
[validate:strict] Total failure cases: 23
```

Real IBM dataset ke andar **11 rows** aisi hain jahan `tenure == 0` hai aur `TotalCharges` mein number ke bajaye **blank whitespace `" "`** pada hua hai!

Important difference: `""`, `" "`, `None`, aur `NaN` same nahi hote. Agar aap sirf `.isna()` check karte, toh ye whitespace bug silently slip ho jaata!

Ab chaliye **pipeline mode** run karte hain, jo controlled business rule enforce karta hai: blank `TotalCharges` **sirf tab allowed hai jab `tenure == 0`** ho — agar `tenure > 0` par blank ho, negative charge ho, ya duplicate `customerID` ho, toh pipeline turant fail hogi!

```powershell
uv run python -m telco_churn.data.validate --mode pipeline
```

Output:
```text
[validate:pipeline] PASSED (7,043 rows validated cleanly).
```

---

# PART 10 – DATA CLEANING & LOCKED 80/20 SPLIT (25:00–29:00)

[SCREEN: PowerShell terminal + open `src/telco_churn/data/clean.py` and `split.py`]

Ab `clean` stage run karte hain:

```powershell
uv run python -m telco_churn.data.clean
```

Output:
```text
[clean] Saved data\processed\telco_clean.parquet (7,043 rows x 11 cols, churn_rate=26.54%, nulls=0)
```

Yahan `clean.py` ne:
1. Sirf `tenure == 0` waale blank `TotalCharges` ko `0.0` coerce kiya — baaki sab customers ke **actual historical `TotalCharges`** preserve kiye (hum blindly `tenure × MonthlyCharges` se overwrite nahi karte!).
2. `customerID` drop kiya, `Churn` ko `0/1` encode kiya, aur **post-clean strict Pandera gate** pass kiya (`nulls=0`).

Ab turant **80/20 stratified holdout split** lock karte hain — EDA se bhi pehle:

```powershell
uv run python -m telco_churn.data.split
```

Output:
```text
[split] Train: 5,634 rows (churn=26.54%) | Test (LOCKED holdout): 1,409 rows (churn=26.54%)
```

Dono splits mein exact **26.54% churn rate** preserved hai, aur `test.parquet` ab untouched locked holdout hai — **zero data leakage**!

---

# PART 11 – TRAIN-ONLY EDA & QUALITY GATES (29:00–33:00)

[SCREEN: PowerShell + Chrome showing `reports/eda/eda_report.html`]

Ab reproducible Plotly EDA report generate karte hain — **strictly `train.parquet` par**:

```powershell
uv run python -m telco_churn.data.eda
Start-Process reports\eda\eda_report.html
```

Browser mein 3 key insights dekhiye:
1. **Target Class Balance:** 73.46% Stay vs 26.54% Churn — yahi woh **~73% Accuracy Trap** hai jise hum Episode 3 mein live expose karenge!
2. **Contract vs Churn:** Month-to-month contracts mein churn sabse zyada hai (~42%+), Two-year contracts mein bohot kam.
3. **Tenure & MonthlyCharges:** Low tenure aur high MonthlyCharges waale customers high-risk cluster mein hain.

Finally, hum apne automated quality gates verify karte hain:

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy src configs
uv run pytest tests/unit/test_config.py tests/unit/test_validation_and_clean.py tests/contract/test_feature_contract.py
```

Sab green!

---

# PART 12 – EPISODE RECAP & QUICK QUIZ (33:00–34:00)

[CAMERA: Full face camera]

Toh aaj humne Zone 1 complete kiya:
- `uv` + `src`-layout deterministic setup Windows 11 par,
- `params.yaml` + strict Pydantic v2 config & 9-feature contract,
- IBM Telco CSV ingestion (sole DVC owner),
- Split Pandera validation (11 real whitespace rows live caught!),
- Clean zero-null Parquet + locked 80/20 stratified split + train-only Plotly EDA!

**Quick Comment Quiz:** Agar koi `params.yaml` mein galti se `classification_threshold: 0.50` daal de, toh kya hoga? Comment mein answer likhiye! *(Full 5-question quiz + answers repo ke `youtube/ep-01-setup-eda/03_ASSIGNMENTS_AND_SOLUTIONS.md` mein hain.)*

---

# PART 13 – ASSIGNMENT & NEXT EPISODE (34:00–35:00)

[CAMERA: Full face camera]

Aapke liye 3 hands-on assignments (`youtube/ep-01-setup-eda/03_ASSIGNMENTS_AND_SOLUTIONS.md` mein hints + solutions ke saath):
1. Negative `MonthlyCharges = -10.0` ke liye Pandera unit test likhiye.
2. `eda.py` mein `PaperlessBilling` ka churn breakdown add karke analyze kijiye.
3. `CustomerFeatures` mein invalid `PaymentMethod="Bitcoin"` test kijiye.

**Next Episode (Episode 2 – `ep-02-dvc-features`):** Hum complete **DVC DAG** build karenge aur live dekhenge ki kaise `dvc repro` unchanged stages skip karta hai aur `tuning.n_trials` change karne par data validation dobara run nahi hoti — plus leak-free `ColumnTransformer`!

Video ko **Like** kijiye, **Santosh Analytics** ko subscribe kijiye, aur milte hain Episode 2 mein.

**Happy Learning!**
