# Episode 1: Build an End-to-End MLOps Project | Setup, Data Ingestion, Validation & EDA

**Series:** End-to-End Telco Churn MLOps  
**Channel:** Santosh Analytics  
**Episode:** 01 – Setup, Contracts, Data Validation & EDA (`ep-01-setup-eda`)  
**Target duration:** 40–45 minutes  
**🤔 Kyun? boxes:** Har major step ke baad ek short "why" explanation (blockquote). Video lamba lage toh har box self-contained hai — shorten ya skip kar sakte hain. *(Part timestamps neeche purane hain; recording ke baad update kijiye.)*  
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

Aur ek promise: is series mein hum sirf *"ye command chalao"* nahi bolenge. Har step ke baad ek **🤔 Kyun?** box aayega — ye step kyun, ye file kyun, aur humne ye decision kyun liya. Kyunki interview mein aur real job mein *"kyun"* hi aapko alag banata hai — commands toh koi bhi copy kar sakta hai!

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

> **🤔 Kyun ye dataset?**
> - **Public aur free:** Koi bhi viewer bina signup ke same data download karke har step khud reproduce kar sakta hai.
> - **Chhota (~7,043 rows):** Poora pipeline laptop par ~1 minute mein chal jaata hai, toh aap tools seekhne par focus karte ho, wait karne par nahi.
> - **Real problems ke saath:** Isme asli data issues hain (hidden blank values, imbalanced target) — perfect "clean" toy dataset se aap real-world validation nahi seekh paate.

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

> **🤔 Kyun "ek tool = ek kaam"?**
> - Jab har tool ki ek clear responsibility hoti hai, toh problem aane par aapko pata hota hai kahan dekhna hai. Data galat? → Pandera. Model version galat? → MLflow.
> - Koi bhi tool baad mein replace karna easy hai (jaise DagsHub ki jagah S3) — baaki system ko touch kiye bina.
> - **Kyun Kubernetes nahi?** Ek single API + UI ke liye Kubernetes overkill hai. Pehle basics solid karo; jab traffic sach mein bade, tab scale karo.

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

> **🤔 Kyun `uv`, `pip` + `requirements.txt` kyun nahi?**
> - **Lockfile (`uv.lock`):** `requirements.txt` mein aksar sirf top-level packages hote hain. `uv.lock` har chhoti-badi dependency ka exact version aur hash lock karta hai — isliye 6 mahine baad bhi `uv sync` same environment banata hai.
> - **Python bhi manage karta hai:** Alag se Python 3.12 install karne ki zaroorat nahi — `uv` khud download kar leta hai. Beginners ka "Python version mismatch" wala dard khatam.
> - **Speed:** `pip` se kai guna fast — CI aur Docker builds bhi fast hote hain.
> - **`uv run` kyun?** Ye hamesha project ke `.venv` se command chalata hai. "Virtual environment activate karna bhool gaya" wali galti hi nahi hoti.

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

> **🤔 Kyun ye structure?**
> - **Kyun `src/` layout?** Code ek proper installable package (`telco_churn`) ban jaata hai. Tests, notebooks, DVC aur Docker — sab `from telco_churn... import ...` likhte hain aur sab jagah *same* code chalta hai.
> - **Kyun notebooks mein logic nahi?** Notebook explore karne ke liye best hai, lekin usse test, review ya automate karna mushkil hai. Isliye hum notebook mein experiment karte hain, phir kaam ki cheez `src/` mein move kar dete hain (humare `notebooks/` folder mein yahi flow hai).
> - **Kyun har stage ki alag file (`ingest.py`, `validate.py`, `clean.py` ...)?** Ek file = ek kaam. DVC har file ko alag stage ki tarah track karta hai, toh ek file badalne par sirf wahi stage aur uske baad wale dobara chalte hain (Episode 2 mein live dekhenge).
> - **Kyun `configs/` alag aur `params.yaml` root par?** Settings (numbers jo badal sakte hain) aur code (logic) alag rakhne se aap code chhuye bina experiment kar sakte ho.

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

> **🤔 Kyun `params.yaml` + Pydantic?**
> - **Kyun YAML file?** Saare "dials" (trials, thresholds, split size) ek jagah — aur Episode 2 mein DVC isi file ko dekh kar decide karega ki kaunsa stage dobara chalana hai.
> - **Kyun Pydantic se validate?** Typo (`n_trial` instead of `n_trials`) ya galat value (`test_size: 5`) pipeline ke *shuru* mein hi pakdi jaati hai — 1 minute training ke baad crash hone se behtar hai 1 second mein clear error milna. Isse **"fail fast"** kehte hain.
>
> **🤔 Kyun ek alag `contracts/features.py`?**
> - Agar training mein feature list ek jagah likhi ho aur API mein doosri jagah, toh ek din koi ek jagah badlega aur doosri bhool jaayega — model production mein galat inputs dekhega aur **koi error bhi nahi aayega**. Ise **train-serve skew** kehte hain. Ek file = ek source of truth = ye problem possible hi nahi.
>
> **🤔 Kyun sirf 9 features (21 columns mein se)?**
> - `customerID` sirf ek ID hai — model ko kuch nahi sikhata, ulta memorize karwa sakta hai.
> - `gender`, `SeniorCitizen` jaise demographics humne jaan-boojh kar model se bahar rakhe (fairness), lekin `SeniorCitizen` ko audit ke liye rakha hai (Episode 3).
> - Kam features = chhota API contract aur simple UI form. Ye ek **design decision** hai: thodi accuracy ke badle simplicity aur fairness. Aap chaho toh baad mein features add karke compare kar sakte ho!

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

> **🤔 Kyun ek alag `ingest` step?**
> - **Kyun download ko script mein?** Agar har banda browser se CSV download kare, toh koi purani file use karega, koi nayi. Script se sabko *same source, same file* milti hai.
> - **Kyun pehle temp file, phir rename ("atomic write")?** Agar download beech mein toot jaaye, toh aadhi-adhuri file kabhi asli `telco_churn.csv` jaisi nahi dikhegi — purani achhi file safe rahegi.
> - **Kyun columns check?** Agar source website ne kabhi column ka naam badal diya, toh hum yahin rukenge — model training ke beech mein ajeeb error se nahi.
> - **Kyun `sha256` print?** Ye file ka fingerprint hai. Agar kal fingerprint badla, toh aapko turant pata chalega ki source data badal gaya hai.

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
[validate:strict] FAILED on data\raw\telco_churn.csv: 11 bad row(s)
      customerID  tenure TotalCharges
488   4472-LVYGI       0          ' '
753   3115-CZMZD       0          ' '
936   5709-LVOEQ       0          ' '
...
```

Real IBM dataset ke andar **11 rows** aisi hain jahan `tenure == 0` hai aur `TotalCharges` mein number ke bajaye **blank whitespace `" "`** pada hua hai! (Output mein `' '` quotes ke saath isliye dikh raha hai taaki invisible space bhi screen par nazar aaye.)

Important difference: `""`, `" "`, `None`, aur `NaN` same nahi hote. Agar aap sirf `.isna()` check karte, toh ye whitespace bug silently slip ho jaata!

Ab chaliye **pipeline mode** run karte hain, jo controlled business rule enforce karta hai: blank `TotalCharges` **sirf tab allowed hai jab `tenure == 0`** ho — agar `tenure > 0` par blank ho, negative charge ho, ya duplicate `customerID` ho, toh pipeline turant fail hogi!

```powershell
uv run python -m telco_churn.data.validate --mode pipeline
```

Output:
```text
[validate:pipeline] PASSED (7,043 rows validated cleanly).
```

> **🤔 Kyun validation, aur woh bhi cleaning se *pehle*?**
> - **"Garbage in, garbage out":** Model kabhi complain nahi karta — galat data par bhi khushi-khushi train ho jaata hai. Validation woh guard hai jo galat data ko model tak pahunchne hi nahi deta.
> - **Kyun pehle?** Cleaning code data ko *badal* deta hai. Agar hum pehle validate na karein, toh cleaning chupchaap galtiyon ko chhupa sakta hai.
> - **Kyun Pandera, simple `assert` kyun nahi?** Pandera schema ek readable "rulebook" hai (column, type, allowed values) — koi bhi padh kar samajh sakta hai ki data kaisa hona chahiye. Aur `lazy=True` ek saath *saari* galtiyan dikhata hai, ek-ek karke nahi.
> - **Kyun do modes (strict + pipeline)?** Strict mode problem ko *dikhane* ke liye hai (camera demo). Pipeline mode ek *business rule* hai: blank sirf naye customers (`tenure == 0`) ke liye allowed hai, kyunki unka abhi tak bill bana hi nahi. Agar hum hamesha strict chalate, toh pipeline kabhi aage hi nahi badhti; agar rule hi na hota, toh asli galtiyan (blank with `tenure > 0`) chupchaap nikal jaatin.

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

> **🤔 Kyun ye cleaning decisions?**
> - **Kyun blank → `0.0`?** `tenure == 0` matlab customer abhi-abhi juda hai, ek bhi bill nahi bana. Toh unka total charge sach mein `0` hai — ye guess nahi, ye sahi value hai.
> - **Kyun 11 rows drop nahi ki?** Woh real naye customers hain. Unhe hata dete toh model ne naye customers kabhi dekhe hi nahi hote — aur production mein naye customers roz aate hain!
> - **Kyun sabka `TotalCharges` = `tenure × MonthlyCharges` nahi kiya?** Asli `TotalCharges` real billing history hai (price changes, discounts sab included). Formula se overwrite karte toh sachchi information kho dete.
> - **Kyun `Churn` ko `0/1`?** Models numbers samajhte hain, "Yes/No" text nahi.
> - **Kyun cleaning ke *baad* phir se check?** Ye humare apne code ki galtiyan pakadta hai. Agar humne clean karte waqt koi bug daal diya, toh model tak pahunchne se pehle hi pata chal jaayega.
> - **Kyun Parquet, CSV kyun nahi?** CSV sab kuch text bana deta hai — read karte waqt types (int, float) dobara guess karne padte hain, aur yahi guessing humara `" "` bug laayi thi! Parquet types yaad rakhta hai, chhota hai aur fast padhta hai.

Ab turant **80/20 stratified holdout split** lock karte hain — EDA se bhi pehle:

```powershell
uv run python -m telco_churn.data.split
```

Output:
```text
[split] Train: 5,634 rows (churn=26.54%) | Test (LOCKED holdout): 1,409 rows (churn=26.54%)
```

Dono splits mein exact **26.54% churn rate** preserved hai, aur `test.parquet` ab untouched locked holdout hai — **zero data leakage**!

> **🤔 Kyun split itni jaldi — EDA se bhi pehle?**
> - Test set ek "final exam" hai. Agar aapne exam ke questions pehle hi dekh liye (EDA mein test data dekh kar decisions liye), toh aapka score aapki asli ability nahi batayega. Isliye exam paper pehle hi seal kar dete hain.
> - **Kyun `stratify`?** Sirf 26.54% customers churn karte hain. Random split mein test set mein kabhi 24% churn aa sakta hai, kabhi 29% — score kismat par depend karega. Stratify dono sets mein same ratio guarantee karta hai. *(Interactive lab `05_interactive_data_quality_lab.html`, tab 3 mein ye live dikhaiye!)*
> - **Kyun 80/20?** ~1,409 test customers itne hain ki metrics stable rahein, aur 80% data training ke liye bach jaata hai. Ye ek common, safe default hai.
> - **Kyun `seed: 42`?** Same seed = har baar same split. Bina seed ke har run mein alag customers test mein jaate, aur results compare hi nahi ho paate.
> - **Kyun files mein save (`train.parquet`, `test.parquet`)?** Aage ka har stage *exactly same* rows padhega — koi stage galti se apna alag split nahi bana sakta.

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

> **🤔 Kyun EDA ek script mein, notebook mein kyun nahi?**
> - Script se EDA **reproducible** ban jaata hai — data badla toh `dvc repro` report khud dobara bana dega. Notebook mein aapko yaad se re-run karna padta.
> - **Kyun HTML + JSON dono?** HTML insaanon ke liye (interactive Plotly charts, bina Python ke browser mein khulta hai). JSON machines ke liye — numbers compare karne aur Git mein badlav dekhne ke liye.
> - **Kyun sirf `train.parquet`?** Wahi "exam paper seal" wala rule — test data dekh kar liye gaye decisions test score ko jhootha bana dete hain.

Finally, hum apne automated quality gates verify karte hain:

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy src configs
uv run pytest tests/unit/test_config.py tests/unit/test_validation_and_clean.py tests/contract/test_feature_contract.py
```

Sab green!

> **🤔 Kyun Episode 1 mein hi quality checks?**
> - **`ruff`:** Style aur common bugs (unused imports, galat comparisons) seconds mein pakadta hai.
> - **`mypy`:** Type galtiyan pakadta hai (jaise string ki jagah number bhejna) — code chalane se pehle hi.
> - **`pytest`:** Prove karta hai ki humare rules (jaise "blank sirf `tenure == 0` par allowed") sach mein kaam karte hain — aur kal koi code badle toh bhi kaam karte rahein.
> - Jitni jaldi aadat daaloge, utna kam dard. Episode 5 mein GitHub Actions *yahi exact commands* har Pull Request par automatically chalayega.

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
