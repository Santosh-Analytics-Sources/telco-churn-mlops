# Episode 1 Video Script — Production MLOps Setup, Data Contracts, Split Pandera & Leak-Free EDA (`ep-01-setup-eda`)

- **Series:** End-to-End MLOps on Windows 11 (`telco-churn-mlops` v1.1)
- **Target Duration:** ~25–28 minutes
- **Language:** Natural Hinglish (conversational Hindi + clear English technical terms)
- **Production Setup:** Windows 11, OBS Studio, DaVinci Resolve Free, Kreo Owl 4K Pro (Face / PiP), Hollyland Lark A1 Mic
- **Repo:** `https://github.com/Santosh-Analytics-Sources/telco-churn-mlops`

---

## Camera & Screen Cues Legend
- `[FULL FACE]` — Kreo Owl 4K Pro full-screen (intro, transitions, quiz pauses, outro)
- `[SCREEN + PIP]` — VS Code / PowerShell / Browser with face in bottom-right PiP
- `[INTERACTIVE HTML]` — Open `youtube/ep-01-setup-eda/04_interactive_pipeline_visualizer.html` in Chrome (F11 fullscreen or zoomed 110%)
- `[ON-SCREEN TEXT]` — Clean English callout added in DaVinci Resolve Free

---

## 1. Hook, Introduction & Learning Objectives (00:00 – 03:30)

### [00:00 – 01:00] Hook — The Jupyter Notebook Trap
`[FULL FACE]`
`[ON-SCREEN TEXT: "Notebook ML != Production MLOps"]`

> **Narration:**
> "Namaste dosto! Welcome to Santosh Analytics. Aaj hum start kar rahe hain ek **real-world, end-to-end MLOps crash course** — bilkul scratch se, aapke apne **Windows 11 laptop** par, bina kisi GPU ya mehenge cloud cluster ke!
>
> Lekin shuru karne se pehle ek honest sawaal: Kitni baar aapne Kaggle se dataset download kiya, ek Jupyter Notebook mein `train_test_split` aur `XGBoost` chalaya, 85% accuracy aayi, aur socha — *'Bas, ML project complete!'*?
>
> Real companies mein wahan se kaam **start** hota hai! Production mein raw data ke andar achanak blank spaces aa jaate hain, notebook ka code duplicate ho jaata hai, test set ka data EDA mein leak ho jaata hai, aur jab model deploy hota hai toh API crash kar jaati hai.
>
> Is 6-episode series mein hum ek complete **Telco Customer Churn MLOps system** banayenge — data ingestion se lekar CI/CD, Docker, FastAPI, Streamlit aur live Drift Monitoring tak. Aur **Episode 1** mein hum woh foundation rakhenge jo 90% beginners skip kar dete hain!"

### [01:00 – 03:30] Business Problem, Static Snapshot Caveat & Episode 1 Objectives
`[INTERACTIVE HTML — Overview Tab]`
`[ON-SCREEN TEXT: "IBM Telco Churn (~7,043 rows, 21 cols) | Static Snapshot Classification"]`

> **Narration:**
> "Pehle business problem samajhte hain. Telecom companies mein naya customer acquire karna bohot mehenga hota hai, lekin agar existing customer chhod ke chala jaye — jise hum **Churn** kehte hain — toh seedha revenue loss hota hai.
>
> Hum use kar rahe hain **IBM Telco Customer Churn** dataset (~7,043 customers, 21 columns). Ek bohot important data-science honesty note yahin par: yeh dataset ek **static snapshot** hai, chronological time-series nahi. Iska matlab hum **held-out customers** par churn classification evaluate karenge. Real production mein agar aapko 'next month churn' forecast karna ho, toh aapko customer observation timestamps, feature windows, label maturity rules aur temporal train/test split chahiye hote hain. Yeh distinction interview mein aapko immediately stand out karwa dega!
>
> Aaj ke Episode 1 ke **5 concrete learning objectives** hain:
> 1. **Modern Python Packaging (`uv` + `src`-layout):** Fast, deterministic environment setup Windows 11 par.
> 2. **Single Source of Truth (`params.yaml` + Pydantic v2):** Hardcoded magic numbers ko goodbye kehna.
> 3. **Shared 9-Feature Contract (`contracts/features.py`):** Training aur serving mein exact same schema enforce karna.
> 4. **Split Pandera Validation (Live Failure Demo!):** Real IBM dataset ke andar chupe hue 11 corrupt whitespace rows ko camera par pakadna!
> 5. **Strict 80/20 Holdout Split + Train-Only EDA:** Zero data leakage guarantee ke saath interactive Plotly HTML report banana.
>
> Chaliye seedha core concepts aur Windows 11 setup par chalte hain!"

---

## 2. Core Concepts Explained Step by Step (03:30 – 07:30)

### [03:30 – 05:30] Why `uv`, `src`-Layout & `params.yaml` + Pydantic?
`[INTERACTIVE HTML — Pipeline Architecture View]`
`[ON-SCREEN TEXT: "uv = 10-100x faster pip + lockfile | src/ layout prevents import bugs"]`

> **Narration:**
> "Teen cheezein jo ek amateur repo ko production repo se alag karti hain:
>
> **Pehla: `uv` aur `uv.lock`.** Pehle log `pip install` aur `requirements.txt` use karte the, jismein 'mere laptop pe chal raha hai, CI mein fail ho gaya' waali problem aati thi. `uv` Rust mein bana hai, 10 se 100x fast hai, Python versions khud manage karta hai, aur `uv.lock` se har machine — aapka Windows laptop ho ya GitHub Actions ka Ubuntu runner — exact same package versions install karta hai.
>
> **Doosra: `src`-layout (`src/telco_churn/`).** Jab aap code `src/` folder ke andar rakhte hain, toh Python accidentally local folder se incomplete modules import nahi karta — woh hamesha properly installed package hi test karta hai.
>
> **Teesra: `params.yaml` + Pydantic v2 (`configs/settings.py`).** Saare hyperparameters, feature lists, split ratios, aur drift thresholds ek hi file `params.yaml` mein rehte hain. Aur humne Pydantic v2 mein `extra='forbid'` lagaya hai — matlab agar kisi ne `params.yaml` mein galti se typo kar diya ya hardcoded `classification_threshold: 0.50` daal diya, toh pipeline **start hone se pehle hi fail** ho jayegi!"

### [05:30 – 07:30] The Real-World `TotalCharges` Trap & Zero-Leakage Rule
`[INTERACTIVE HTML — Click 'Pandera Trap Simulator' Tab]`
`[ON-SCREEN TEXT: "Real Bug: 11 rows have TotalCharges == ' ' (whitespace)!"]`

> **Narration:**
> "Ab dekhiye sabse mazedaar concept. IBM Telco dataset mein 11 aise naye customers hain jinka `tenure == 0` hai aur unke `TotalCharges` column mein number ki jagah ek **blank space `" "`** pada hua hai!
>
> Agar aap blind `pandas.read_csv()` chalayenge, toh `TotalCharges` silent tarike se `object` (string) ban jayega. Isliye hum **Split Pandera Validation** use karte hain:
> - **Strict Mode (`--mode strict`):** Yeh raw CSV par strict numeric check chalata hai aur turant un 11 rows ko pakad kar FAIL karta hai — taaki aapko dikhe data quality gate kaise kaam karta hai.
> - **Pipeline Mode (`--mode pipeline`):** Yeh business rule enforce karta hai — blank `TotalCharges` **sirf tab allowed hai jab `tenure == 0`** ho! Agar `tenure > 0` aur `TotalCharges` blank ho, ya negative charge ho, ya duplicate `customerID` ho, toh pipeline turant ruk jaati hai!
> - **Clean Stage (`clean.py`):** Yeh sirf `tenure == 0` waale blanks ko `0.0` set karta hai, `customerID` drop karta hai, aur phir ek **post-clean strict Pandera gate** chalata hai — **zero nulls allowed**!
>
> Aur cleaning ke **turant baad**, EDA karne se bhi pehle, hum **80/20 stratified split** karke 20% `test.parquet` ko lock kar dete hain. Humari EDA report **sirf 80% `train.parquet`** par banti hai — zero data leakage!"

---

## 3. Windows 11 Installation & Hands-On Setup (07:30 – 11:00)

### [07:30 – 09:30] Installing `uv` & Cloning the Repo on Windows 11
`[SCREEN + PIP — Windows Terminal (PowerShell)]`
`[ON-SCREEN TEXT: "Windows 11 PowerShell Setup (No GPU needed!)"]`

> **Narration:**
> "Chaliye ab hands-on karte hain! Windows 11 par PowerShell open kijiye. Sabse pehle verify kijiye ki Git aur `uv` installed hain. Agar `uv` installed nahi hai, toh yeh ek single official PowerShell command chalaiye:"

```powershell
# 1. Install uv on Windows 11 (if not installed)
powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"

# 2. Restart terminal, then verify uv and git
uv --version
git --version
```

> **Narration:**
> "Ab repository clone kijiye aur `uv sync` chalaiye. Dekhiye `uv` kitni speed se Python 3.12 aur saare locked packages `.venv` ke andar install karta hai:"

```powershell
git clone https://github.com/Santosh-Analytics-Sources/telco-churn-mlops.git
cd telco-churn-mlops
uv sync
```

### [09:30 – 11:00] Repo Walkthrough in VS Code
`[SCREEN + PIP — VS Code Explorer]`
`[ON-SCREEN TEXT: "Key Files: params.yaml | configs/settings.py | src/telco_churn/contracts/features.py"]`

> **Narration:**
> "VS Code mein folder structure dekhiye — kitna clean aur modular hai:
> - `pyproject.toml` aur `uv.lock` — packaging, `ruff`, `mypy`, `pytest` config.
> - `params.yaml` — single source of truth. Notice kijiye: koi static threshold hardcoded nahi hai; OOF policy (`target_recall: 0.65`, `min_precision: 0.45`) defined hai.
> - `configs/settings.py` — Pydantic v2 validator jo `params.yaml` aur `.env` dono ko type-safe banata hai.
> - `src/telco_churn/contracts/features.py` — humare exact **9 features** (3 numeric: `tenure`, `MonthlyCharges`, `TotalCharges`; 6 categorical: `Contract`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `PaperlessBilling`). Yahi contract training, FastAPI aur Streamlit teeno share karte hain!
> - Ek quick note `TotalCharges` ke baare mein: dataset mein `TotalCharges` actual historical billing hai — `tenure * MonthlyCharges` sirf ek approximation hai jo baad mein UI mein clearly labeled optional estimate ke roop mein dikhegi."

---

## 4. Real-World Hands-On Demo — Running Episode 1 End-to-End (11:00 – 19:00)

### [11:00 – 12:30] Step 1: Ingest Raw IBM Telco CSV (Sole DVC Owner)
`[SCREEN + PIP — PowerShell]`
`[ON-SCREEN TEXT: "Step 1: Ingest -> data/raw/telco_churn.csv (7,043 rows x 21 cols)"]`

> **Narration:**
> "Chaliye step by step Episode 1 pipeline chalate hain! Sabse pehle raw data ingest karte hain:"

```powershell
uv run python -m telco_churn.data.ingest
```

> **Narration:**
> "Output dekhiye:
> `[ingest] Saved data\raw\telco_churn.csv (7,043 rows x 21 cols, sha256=16320c9c1ec7)`
> Notice kijiye isne download karke required columns verify kiye, atomic write kiya, aur SHA-256 hash print kar diya. Aur DVC mein bhi `ingest` stage hi `data/raw/telco_churn.csv` ka sole owner hai — koi duplicate `data/raw.dvc` file nahi!"

### [12:30 – 14:30] Step 2: Live Camera Demo — Strict Pandera Catches the Whitespace Bug!
`[SCREEN + PIP — PowerShell]`
`[ON-SCREEN TEXT: "CAMERA DEMO: Strict Pandera catches real blank TotalCharges rows!"]`

> **Narration:**
> "Ab aata hai Episode 1 ka best moment! Hum raw CSV par **strict mode** validation chalate hain:"

```powershell
uv run python -m telco_churn.data.validate --mode strict
```

> **Narration:**
> "BOOM! Dekhiye screen par:
> `[validate:strict] FAILED on data\raw\telco_churn.csv!`
> `TotalCharges | coerce_dtype('float64')` — 23 failure cases!
> Yeh koi fake synthetic error nahi hai — yeh real IBM dataset ka actual whitespace bug hai! Bina Pandera ke yeh silently aapke pipeline mein ghus jaata.
>
> Ab chaliye **pipeline mode** chalate hain, jo business rule check karta hai: blank `TotalCharges` sirf `tenure == 0` par allowed hai:"

```powershell
uv run python -m telco_churn.data.validate --mode pipeline
```

> **Narration:**
> "`[validate:pipeline] PASSED (7,043 rows validated cleanly).`
> Kitna clean! Agar kisi row mein `tenure > 0` hota aur `TotalCharges` blank hota, ya duplicate `customerID` hota, toh pipeline mode bhi usko pakad kar rok deta."

### [14:30 – 17:00] Step 3: Clean (Post-Clean Strict Gate) → Locked 80/20 Split → Train-Only EDA
`[SCREEN + PIP — PowerShell + Browser for eda_report.html]`
`[ON-SCREEN TEXT: "Clean (0 nulls) -> Locked 80/20 Split -> Train-Only Plotly EDA"]`

> **Narration:**
> "Ab chalate hain `clean`, `split`, aur `eda` stages:"

```powershell
uv run python -m telco_churn.data.clean
uv run python -m telco_churn.data.split
uv run python -m telco_churn.data.eda
```

> **Narration:**
> "Har ek output ko dhyan se padhiye:
> 1. `[clean] Saved data\processed\telco_clean.parquet (7,043 rows x 11 cols, churn_rate=26.54%, nulls=0)` — `customerID` drop ho gaya, 11 zero-tenure blanks safely `0.0` ban gaye, aur strict post-clean Pandera check pass hua with **0 nulls**!
> 2. `[split] Train: 5,634 rows (churn=26.54%) | Test (LOCKED holdout): 1,409 rows (churn=26.54%)` — Dono splits mein exact **26.54% churn rate**! Aur `test.parquet` ab locked hai.
> 3. `[eda] Wrote reports\eda\eda_report.html and reports\eda\summary.json (train rows=5,634)`
>
> Chaliye `reports\eda\eda_report.html` ko browser mein open karte hain!"

```powershell
Start-Process reports\eda\eda_report.html
```

> **Narration:**
> "Look at that interactive Plotly dashboard!
> - **Chart 1 (Class Balance):** 73.46% customers 'No Churn' hain aur sirf 26.54% 'Churn' hain — matlab agar ek dumb model sabko 'No Churn' bol de, toh bhi **73.46% accuracy** aa jayegi! Episode 3 mein hum is accuracy trap ko live expose karenge.
> - **Chart 2 (Contract vs Churn):** Month-to-month customers ka churn rate sabse zyada (~42%+) hai, jabki Two-year contracts mein bohot kam (~3%).
> - **Chart 3 & 4 (Tenure & MonthlyCharges):** Naye customers (low tenure) aur high MonthlyCharges waale customers sabse zyada churn kar rahe hain!"

### [17:00 – 19:00] Step 4: Engineering Quality Gates (`ruff`, `mypy`, `pytest`)
`[SCREEN + PIP — PowerShell]`
`[ON-SCREEN TEXT: "Quality Gates: ruff (lint/format) + mypy (types) + pytest (contracts)"]`

> **Narration:**
> "Production MLOps mein 'chal gaya' kaafi nahi hota — hum automated tests aur static checks chalate hain:"

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy src configs
uv run pytest tests/unit/test_config.py tests/unit/test_validation_and_clean.py tests/contract/test_feature_contract.py
```

> **Narration:**
> "Sab green! Humare unit tests literally prove karte hain ki:
> - `params.yaml` mein hardcoded `classification_threshold` reject hota hai,
> - Strict Pandera blank `TotalCharges` pakadta hai aur pipeline mode `tenure > 0` blank ko reject karta hai,
> - `contracts/features.py` aur `params.yaml` exact 9 features par 100% synced hain!"

---

## 5. Common Mistakes & Windows 11 Troubleshooting (19:00 – 21:00)

`[FULL FACE -> SCREEN + PIP]`
`[ON-SCREEN TEXT: "Top 4 Beginner Mistakes on Windows 11"]`

> **Narration:**
> "Chaar common mistakes jo beginners Windows 11 par karte hain:
> 1. **PowerShell mein `&&` use karna:** Windows PowerShell 5.1 mein `&&` kaam nahi karta — commands ko alag line par chalaiye ya `;` use kijiye.
> 2. **PowerShell ExecutionPolicy error jab `uv` install karte hain:** Hamesha `-ExecutionPolicy ByPass` flag use kijiye jo maine command mein diya hai.
> 3. **EDA pure dataset par chala dena (Data Leakage):** Hamesha split pehle kijiye, EDA sirf `train.parquet` par!
> 4. **Blindly `TotalCharges = tenure * MonthlyCharges` maan lena:** Yaad rakhiye, training mein actual historical `TotalCharges` use hota hai; multiplication sirf ek fallback estimate hai jab billing history available na ho."

---

## 6. Quick Knowledge Check — 5 Interactive Quizzes (21:00 – 23:30)

`[FULL FACE + ON-SCREEN QUIZ CARDS]`

> **Narration:**
> "Video pause karke comment section mein apna score zaroor likhiyega! 5 quick questions:
>
> **Quiz 1:** IBM Telco dataset ke raw CSV mein `TotalCharges` column string kyun ban jaata hai?
> - A) Currency symbol `$` ki wajah se
> - B) 11 `tenure == 0` rows mein whitespace `" "` ki wajah se
> - C) Negative values ki wajah se
> *(Pause 3s)* **Correct Answer: B!** Un 11 rows mein blank space `" "` hota hai, jise humara `--mode strict` Pandera check pakadta hai.
>
> **Quiz 2:** Humne `eda.py` ko `telco_clean.parquet` ke bajaye `train.parquet` par kyun chalaya?
> - A) File chhoti hoti hai isliye
> - B) Holdout test set se data leakage rokne ke liye
> - C) Plotly 5,000 rows se zyada plot nahi kar sakta
> *(Pause 3s)* **Correct Answer: B!** Test set ko modeling aur EDA decisions se bilkul untouched rakhna chahiye.
>
> **Quiz 3:** Agar koi developer `params.yaml` mein `classification_threshold: 0.50` add kar de, toh `configs/settings.py` kya karega?
> - A) Silently ignore karega
> - B) Pydantic `ValidationError` raise karega (`extra='forbid'`)
> - C) Automatically delete kar dega
> *(Pause 3s)* **Correct Answer: B!** Strict Pydantic schema typos aur unauthorized static thresholds ko immediately block karta hai.
>
> **Quiz 4:** Humare dataset mein ~26.5% churn rate hai. Agar koi model sabko 'No Churn' predict kare, toh uski Accuracy kitni hogi?
> - A) ~26.5%
> - B) ~50.0%
> - C) ~73.5% (with 0% Churn Recall!)
> *(Pause 3s)* **Correct Answer: C!** Yahi famous **Accuracy Trap** hai — isliye Episode 3 mein hum PR-AUC aur Recall use karenge.
>
> **Quiz 5:** `ingest` stage `dvc.yaml` mein `data/raw/telco_churn.csv` own karta hai. Kya humein `dvc add data/raw/telco_churn.csv` bhi chalana chahiye?
> - A) Haan, double safety ke liye
> - B) Nahi! DVC overlapping outputs (`data/raw.dvc` vs `dvc.yaml`) par error deta hai
> *(Pause 3s)* **Correct Answer: B!** Single owner rule — sirf `ingest` stage hi raw CSV own karega!"

---

## 7. Practical Assignments (23:30 – 24:45)

`[SCREEN + PIP — Show youtube/ep-01-setup-eda/03_ASSIGNMENTS_AND_SOLUTIONS.md]`
`[ON-SCREEN TEXT: "3 Hands-On Challenges (Hints + Solutions in Repo!)"]`

> **Narration:**
> "Sirf video dekhne se MLOps nahi aati — khud code karke aati hai! Repo ke `youtube/ep-01-setup-eda/03_ASSIGNMENTS_AND_SOLUTIONS.md` mein maine **3 hands-on assignments** rakhe hain hints aur separate solutions ke saath:
> 1. **Challenge 1 (Pandera Trap Test):** Ek unit test likhiye jo prove kare ki negative `MonthlyCharges = -10.0` pipeline validation ko fail karta hai.
> 2. **Challenge 2 (EDA Insight):** `eda.py` mein `PaperlessBilling` ke hisaab se churn rate add kijiye aur check kijiye ki paperless customers zyada churn karte hain ya kam.
> 3. **Challenge 3 (Contract Guard):** `CustomerFeatures` Pydantic model mein invalid `PaymentMethod: "Bitcoin"` pass karke verify kijiye ki `ValidationError` aata hai."

---

## 8. Summary & Episode 2 Teaser (24:45 – 26:30)

`[FULL FACE]`
`[ON-SCREEN TEXT: "Next: Episode 2 — DVC DAG Caching & Leak-Free ColumnTransformer"]`

> **Narration:**
> "Toh chaliye recap karte hain aaj humne kya build kiya:
> - `uv` + `src`-layout ke saath deterministic Windows 11 setup,
> - `params.yaml` + strict Pydantic v2 config validation,
> - Canonical 9-feature contract (`contracts/features.py`),
> - Split Pandera validation jismein humne real IBM whitespace bug live pakda,
> - Clean zero-null Parquet + locked 80/20 stratified holdout + train-only interactive Plotly EDA!
>
> **Agle Episode (Episode 2 — `ep-02-dvc-features`)** mein hum is poore pipeline ko **DVC DAG** mein convert karenge — aap live dekhenge ki jab hum `dvc repro` doosri baar chalate hain ya `tuning.n_trials` change karte hain, toh DVC unchanged data stages ko automatically skip kar deta hai — aur saath hi banayenge leak-free `ColumnTransformer` feature pipeline!
>
> Agar yeh Episode helpful laga, toh video ko **Like** kijiye, apna Quiz score **comment** mein likhiye, aur **Santosh Analytics** ko subscribe kar lijiye taaki Episode 2 miss na ho. Milte hain agle video mein — happy building!"
