# Episode 2: Build an End-to-End MLOps Project | DVC Pipeline DAG, Smart Caching & Leak-Free Feature Engineering

**Series:** End-to-End Telco Churn MLOps  
**Channel:** Santosh Analytics  
**Episode:** 02 – DVC DAG, Caching & Leak-Free `ColumnTransformer` (`ep-02-dvc-features`)  
**Target duration:** 32–36 minutes  
**🤔 Kyun? boxes:** Har major step ke baad ek short "why" explanation (blockquote). Video lamba lage toh har box self-contained hai — shorten ya skip kar sakte hain. *(Part timestamps neeche purane hain; recording ke baad update kijiye.)*  
**Language:** Hinglish (English technical terminology)  
**Audience:** Data Analysts, Data Scientists, ML Engineers and aspiring MLOps Engineers  
**Production Setup:** Windows 11 · OBS Studio · DaVinci Resolve Free · Kreo Owl 4K Pro · Hollyland Lark A1

---

# PART 1 – INTRODUCTION & HOOK (0:00–2:00)

[VISUAL: Quick flash of `dvc dag` tree + `Stage 'validate' didn't change, skipping` green terminal output + `ColumnTransformer` pipeline diagram.]

**VOICEOVER:**

Namaste dosto! Welcome back to **Santosh Analytics** aur humari **End-to-End Telco Churn MLOps** series ke **Episode 2** mein!

Episode 1 mein humne ek solid foundation banaya: `uv`, `params.yaml` + Pydantic, 9-feature contract, split Pandera validation (jahan 11 real IBM whitespace rows live pakde gaye), clean Parquet, locked 80/20 split, aur train-only EDA.

Lekin ab ek real engineering problem sochiye:

- Abhi aap har script manually run kar rahe ho — `ingest`, phir `validate`, phir `clean`, phir `split`, phir `eda`.
- Kal agar aapne sirf `tuning.n_trials` ko 25 se 50 kiya, toh kya aapko poora data ingestion, validation aur cleaning dobara chalana chahiye? **Bilkul nahi!**
- Aur doosri badi galti jo 80% beginners karte hain: `StandardScaler` aur `OneHotEncoder` ko poori dataset par `fit_transform` kar dete hain — jisse **silent data leakage** hota hai!

Aaj ke Episode 2 mein hum ye dono problems permanently solve karenge:

1. **DVC Pipeline DAG (`dvc.yaml` + `dvc.lock`):** Automated reproducibility aur smart stage caching.
2. **DagsHub DVC Remote:** Large datasets ko Git se bahar rakh ke cleanly version karna.
3. **Leak-Free `ColumnTransformer` (`build_pipeline.py`):** Preprocessing jo har CV fold ke andar independently fit hota hai!

[VISUAL: Display Episode 2 Title Card]

**Episode 2: DVC Pipeline DAG & Leak-Free Features – Let's build it!**

---

# PART 2 – WHY DVC? THE REPRODUCIBILITY PROBLEM (2:00–5:00)

[CAMERA: Full face camera -> switch to `youtube/ep-02-dvc-features/04_interactive_dvc_and_leakage_visualizer.html` Mode 1]

Sabse pehle samajhte hain ki **DVC (Data Version Control)** kyun zaroori hai.

Git source code ke liye amazing hai — `.py`, `.yaml`, `.md` files ke liye.

Lekin agar aap 500 MB ki CSV ya Parquet files Git mein push karoge, toh aapki repository slow aur bloat ho jaayegi.

DVC do major kaam karta hai:

1. **Data Versioning:** Actual data files remote storage (jaise **DagsHub**, S3, ya GCS) par jaati hain, aur Git mein sirf chhote metadata hashes (`dvc.lock`) commit hote hain.
2. **Pipeline DAG & Caching (`dvc.yaml`):** Aap har stage ke `cmd`, `deps`, `params`, aur `outs` declare karte ho. DVC automatically ek **Directed Acyclic Graph (DAG)** banata hai aur sirf wahi stages dobara chalata hai jinke inputs ya parameters change hue hain!

[SCREEN: In Interactive HTML, click "2nd dvc repro" -> watch all stages turn green SKIPPED, then click "Edit tuning.n_trials" -> watch data stages stay SKIPPED while only tune/train/register re-run!]

Dekhiye visual mein — jab hum `tuning.n_trials` change karte hain, toh `ingest`, `validate`, `clean`, `split`, aur `eda` **bilkul skip** ho jaate hain! Sirf `tune` aur uske downstream stages run hote hain.

> **🤔 Kyun DVC? Ek simple `run_all.bat` script kaafi kyun nahi?**
> - **Script har baar sab kuch chalata hai.** 1 parameter badla aur poora pipeline dobara — time waste. DVC sirf badle hue hisse chalata hai.
> - **DVC file ka *content* dekhta hai, date nahi.** `make` jaise tools file ki modified-time dekhte hain; file khol ke bina badle save kar di toh bhi rebuild. DVC content ka hash (MD5) compare karta hai — asli badlav par hi rebuild.
> - **DVC parameters bhi track karta hai.** Kaunsa stage `params.yaml` ka kaunsa hissa use karta hai, ye DVC ko pata hai — normal script ko nahi.
> - **"Kis data se ye model bana tha?"** — ye sawaal 3 mahine baad bhi `dvc.lock` + Git commit se answer ho jaata hai. Yahi asli **reproducibility** hai.

---

# PART 3 – THE SINGLE DVC OWNER RULE (5:00–7:00)

[SCREEN: Open `dvc.yaml` in VS Code at 125% zoom]

Ek real production gotcha jo bohot tutorials mein galat sikhaya jaata hai:

Kai log pehle `dvc add data/raw/telco_churn.csv` chala dete hain (jisse `data/raw.dvc` ban jaati hai) **aur phir** `dvc.yaml` mein `ingest` stage ka `out:` bhi `data/raw/telco_churn.csv` rakh dete hain.

Result? **DVC crash kar jaata hai** — *"overlapping output paths"*!

Humare repo mein frozen rule hai:
- **`ingest` stage in `dvc.yaml` is the SOLE owner of `data/raw/telco_churn.csv`.**
- Hum `data/raw.dvc` **nahi** banate! `dvc.lock` exact MD5 hash track karta hai aur `dvc push` usse DagsHub par upload kar deta hai.

Aur har stage mein dekhiye humne **explicit `params:` keys** diye hain:
- `validate` & `clean`: sirf `params: [data, features]`
- `split`: sirf `params: [data, split]`
- `tune`: `params: [data, features, split, tuning, evaluation]`

Yahi explicit scoping smart caching ko possible banati hai!

> **🤔 Kyun har stage ke `params:` itne carefully likhe?**
> - Agar har stage ko poora `params.yaml` de dete, toh `n_trials` jaisa tuning number badalne par data cleaning bhi dobara chalti — jabki cleaning ka tuning se koi lena-dena hi nahi.
> - Rule simple hai: **stage ko wahi params do jo woh sach mein padhta hai.** Isse DVC exact jaanta hai ki kaunsa badlav kis stage ko affect karta hai.
>
> **🤔 Kyun ek file ka "ek hi owner"?**
> - Agar do cheezein (ek `dvc add` aur ek `ingest` stage) dono claim karein ki `telco_churn.csv` unka output hai, toh DVC confuse ho jaata hai ki file kaun banata hai. Ek owner = koi confusion nahi.

---

# PART 4 – WINDOWS 11 DVC HANDS-ON & DAG INSPECTION (7:00–11:00)

[SCREEN: Windows Terminal (PowerShell) with PiP face in bottom-right]

Chaliye ab Windows 11 PowerShell par live run karte hain!

Sabse pehle DVC version aur pipeline DAG dekhte hain:

```powershell
uv run dvc --version
uv run dvc dag
```

[SCREEN: Zoom into ASCII DAG in terminal]

Dekhiye kitna clean dependency graph DVC ne automatically build kar diya:
```text
ingest -> validate
ingest -> clean -> split -> eda
                    split -> tune -> train_eval -> register
```

Ab agar aap **DagsHub** ko apna free DVC remote banana chahte hain (optional — local cache ke saath bhi poora pipeline 100% chalta hai!), toh ye 4 commands `docs/RUNBOOK.md` mein ready hain:

```powershell
# Optional: Connect DagsHub free DVC remote
uv run dvc remote add -d origin https://dagshub.com/<your-user>/telco-churn-mlops.dvc
uv run dvc remote modify origin --local auth basic
uv run dvc remote modify origin --local user <your-user>
uv run dvc remote modify origin --local password <your-dagshub-token>
uv run dvc push
```

*(Note: `--local` flag aapke token ko `.dvc/config.local` mein rakhta hai jo `.gitignore`d hai — kabhi Git mein leak nahi hoga!)*

> **🤔 Kyun remote storage, aur DagsHub hi kyun?**
> - **Kyun remote?** Local cache sirf aapke laptop par hai. Teammate ya GitHub Actions ko same data chahiye toh woh `dvc pull` karke le sakte hain — bina "WhatsApp par CSV bhej do" ke.
> - **Kyun DagsHub?** Free hai, DVC remote aur MLflow server dono ek jagah deta hai, aur cloud account (AWS/GCP) setup karne ki zaroorat nahi. Beginners ke liye sabse kam setup.
> - **Kyun optional?** Seekhne ke liye local cache kaafi hai — pehle concept samjho, cloud baad mein.

---

# PART 5 – CAMERA DEMO 1: SMART CACHING WITH `dvc repro` (11:00–14:30)

[SCREEN: Windows Terminal (PowerShell)]

Ab chaliye **Camera Acceptance Test #1** live dekhte hain!

Hum Episode 1–2 ke stages (`eda` tak) reproduce karte hain:

```powershell
uv run dvc repro eda
```

Pehli baar `dvc repro` har stage chalayega (`ingest → validate → clean → split → eda`) aur `dvc.lock` update karega.

Ab **bilkul same command doosri baar** chalate hain:

```powershell
uv run dvc repro eda
```

[SCREEN: Highlight terminal output]
```text
Stage 'ingest' didn't change, skipping
Stage 'validate' didn't change, skipping
Stage 'clean' didn't change, skipping
Stage 'split' didn't change, skipping
Stage 'eda' didn't change, skipping
Data and pipelines are up to date.
```

**Zero seconds wasted!** Har stage ka input hash aur parameter hash `dvc.lock` se match hua, toh DVC ne sab skip kar diya.

---

# PART 6 – CAMERA DEMO 2: PARAMETER ISOLATION TEST (14:30–17:00)

[SCREEN: Split view — `params.yaml` on left, PowerShell on right]

Ab **Camera Acceptance Test #2**!

`params.yaml` mein `tuning.n_trials` ko `25` se `30` change karke save karte hain.

Ab terminal mein chalaiye:

```powershell
uv run dvc status
```

Dekhiye! `ingest`, `validate`, `clean`, `split`, aur `eda` **ek bhi stage invalid nahi hua** — sirf `tune` stage change detect karega kyunki sirf `tune` ne `params: [tuning]` declare kiya hai!

Chaliye `n_trials` ko wapas `25` kar dete hain aur `uv run dvc status` se confirm karte hain:

```powershell
uv run dvc status
# Output: Data and pipelines are up to date.
```

---

# PART 7 – THE DATA LEAKAGE TRAP & `ColumnTransformer` (17:00–22:30)

[SCREEN: Open `youtube/ep-02-dvc-features/04_interactive_dvc_and_leakage_visualizer.html` Mode 2]

Ab chalte hain Episode 2 ke doosre pillar par: **Leak-Free Feature Engineering**.

Imagine kijiye aapne `StandardScaler().fit_transform(X)` poore `train.parquet` par chala diya, aur uske baad 5-fold Cross-Validation chalaya.

Problem kya hui?

Fold 1 ke validation rows ka **mean aur standard deviation** already scaler ke andar ghus chuka hai! Iska matlab aapka validation score artificially achha dikhega — jise **Preprocessing Leakage** kehte hain.

Is problem ka bulletproof solution hai: **Scikit-learn `Pipeline` + `ColumnTransformer`**, jo **har CV fold ke andar independently fit** hota hai!

[SCREEN: Open `src/telco_churn/features/build_pipeline.py` in VS Code]

Chaliye `build_pipeline.py` ko line-by-line dekhte hain — sirf ~75 lines, crystal clear:

1. **Numeric Pipeline (3 features: `tenure`, `MonthlyCharges`, `TotalCharges`):**
   - `SimpleImputer(strategy="median")`
   - `StandardScaler()`
2. **Categorical Pipeline (6 features: `Contract`, `InternetService`, `OnlineSecurity`, `TechSupport`, `PaymentMethod`, `PaperlessBilling`):**
   - `SimpleImputer(strategy="most_frequent")`
   - `OneHotEncoder(handle_unknown="ignore", sparse_output=False)` — agar production mein koi naya unseen category aa jaaye, toh crash nahi hoga!
3. **`remainder="drop"`:**
   - Bohot important! Yaad hai humne `SeniorCitizen` ko `test.parquet` mein sirf **fairness slice audit** ke liye rakha tha? `remainder="drop"` guarantee karta hai ki `SeniorCitizen` kabhi accidentally model features mein leak na ho!
4. **`build_model_pipeline(estimator)`:**
   - Har call par ek **fresh unfitted `ColumnTransformer`** ko estimator (`DummyClassifier`, `LogisticRegression`, ya `LightGBM`) ke saath ek single `sklearn.pipeline.Pipeline` mein wrap karta hai.
   - Iska bonus benefit Episode 4 mein milega: FastAPI sirf ek single MLflow Pipeline artifact load karega — preprocessing aur model 100% locked together!

> **🤔 Kyun ye har ek choice?**
> - **Kyun imputers, jab data mein 0 nulls hain?** Aaj 0 nulls hain, kal ka data aisa hi hoga — iski koi guarantee nahi. Imputer ek sasta safety net hai.
> - **Kyun `median`, `mean` kyun nahi?** Ek-do bohot bade values (outliers) mean ko kheench lete hain; median par unka asar nahi padta.
> - **Kyun `StandardScaler`, jab LightGBM ko scaling ki zaroorat hi nahi?** `LogisticRegression` ko zaroorat hai. Hum *ek hi* preprocessor teeno models ke liye use karte hain taaki comparison fair rahe aur code simple rahe — trees par scaling ka koi nuksaan nahi.
> - **Kyun One-Hot, categories ko `0,1,2` number kyun nahi diye?** `Month-to-month=0, One year=1, Two year=2` likhne se model sochega "Two year, One year se double hai" — jo bakwaas hai. One-hot har category ko alag column deta hai, koi nakli order nahi.
> - **Kyun `sparse_output=False`?** Humare paas sirf ~21 columns hain, toh normal (dense) array chhota hai aur SHAP ke saath seedha kaam karta hai.
> - **Kyun sab kuch ek `Pipeline` mein?** Do fayde: (1) cross-validation har fold mein preprocessor ko *dobara* fit karta hai — leakage possible hi nahi; (2) model save karte waqt preprocessing bhi saath save hoti hai, toh production mein "scaler kahan gaya?" wali problem kabhi nahi aati.

---

# PART 8 – TESTING THE FEATURE PIPELINE (22:30–25:00)

[SCREEN: Open `tests/unit/test_feature_pipeline.py` + PowerShell]

Chaliye apne feature pipeline ke automated tests chalate hain:

```powershell
uv run pytest tests/unit/test_feature_pipeline.py -v
```

Dekhiye ye 3 tests kya prove karte hain:
1. `test_preprocessor_uses_only_canonical_9_features_and_drops_audit_cols` — `SeniorCitizen` drop ho gaya aur sirf 9 canonical features transform hue.
2. `test_preprocessor_handles_unseen_categories_and_missing_values` — `Contract="Five year"` (unseen!) aur `MonthlyCharges=NaN` bina crash ke finite array return karte hain!
3. `test_model_pipeline_fits_and_predicts_probabilities` — End-to-end `Pipeline` clean probabilities `[0, 1]` produce karta hai.

> **🤔 Kyun pipeline ke tests?**
> - Preprocessing bugs sabse khatarnaak hote hain kyunki woh *crash nahi karte* — bas chupchaap galat numbers dete hain. Test unhe pakadta hai jo aankh se nahi dikhte (jaise `SeniorCitizen` galti se model mein ghus jaana).
> - Kal koi `build_pipeline.py` badlega toh ye tests turant batayenge ki kuch toota ya nahi — bina manually check kiye.

Quality gates verify karte hain:

```powershell
uv run ruff check .
uv run mypy src configs
```

---

# PART 9 – COMMON MISTAKES & WINDOWS 11 TROUBLESHOOTING (25:00–26:45)

[CAMERA: Full face -> Screen callouts]

Chaar common mistakes jo beginners DVC aur feature engineering mein karte hain:

1. **`dvc add` + `dvc.yaml` overlap:** Raw CSV ko `dvc add` mat kijiye jab `ingest` stage already use own karta ho.
2. **`dvc.lock` ko `.gitignore` mein daal dena:** Galat! `dvc.lock` ko **hamesha Git mein commit** kijiye — wahi aapki data aur pipeline reproducibility lock karta hai!
3. **Scaling before `train_test_split` or outside CV:** Hamesha `ColumnTransformer` ko `Pipeline` ke andar rakh ke fit kijiye.
4. **Windows `dvc repro` slow/offline rebuild:** Agar aap offline kaam kar rahe hain aur `uv run` har stage par lock sync check kare, toh PowerShell mein `$env:UV_NO_SYNC = "1"` set karke `uv run --no-sync dvc repro` chalaiye — instant speed!

---

# PART 10 – 5 INTERACTIVE QUIZZES (26:45–28:30)

[CAMERA: Full face + On-screen quiz cards]

Comment mein apna score out of 5 zaroor likhiye!

1. **DVC mein `dvc.yaml` aur `dvc.lock` mein kya difference hai?**
   - `dvc.yaml` pipeline recipe (stages, deps, params) define karta hai; `dvc.lock` exact MD5 hashes aur parameter values lock karta hai.
2. **Agar `params.yaml` mein `tuning.n_trials` change karein, toh `validate` stage dobara kyun nahi chalta?**
   - Kyunki `validate` stage ke `params:` list mein sirf `[data, features]` hain, `tuning` nahi!
3. **`ColumnTransformer` mein `remainder="drop"` rakhne ka humare repo mein kya critical benefit hai?**
   - `SeniorCitizen` (audit-only column) kabhi model ke training features mein leak nahi hota.
4. **`OneHotEncoder(handle_unknown="ignore")` kyun zaroori hai?**
   - Production mein agar koi unseen category aa jaaye toh inference crash hone ke bajaye safely all-zeros encode hoti hai.
5. **Kya `dvc.lock` ko Git mein commit karna chahiye?**
   - **Haan!** Bina `dvc.lock` ke Git commit ko pata nahi hoga ki kis exact data version se model train hua tha.

---

# PART 11 – PRACTICAL ASSIGNMENTS (28:30–29:30)

[SCREEN: Show `youtube/ep-02-dvc-features/03_ASSIGNMENTS_AND_SOLUTIONS.md`]

Repo ke `youtube/ep-02-dvc-features/03_ASSIGNMENTS_AND_SOLUTIONS.md` mein 3 hands-on challenges hain (hints + separate solutions ke saath):
1. `uv run dvc dag --dot` se DAG inspect kijiye aur verify kijiye ki `eda` stage `test.parquet` par depend **nahi** karta.
2. `test_feature_pipeline.py` mein ek test add kijiye jo prove kare ki `build_preprocessor()` output feature names `get_feature_names()` mein exact `tenure`, `MonthlyCharges`, `TotalCharges` aur one-hot encoded categories return karta hai.
3. `params.yaml` mein `split.seed` ko temporarily `42` → `99` change karke `uv run dvc status` dekhiye — identify kijiye ki kaunse stages invalidate hue aur kaunse skipped rahe (phir `42` restore kar dijiye!).

---

# PART 12 – SUMMARY & EPISODE 3 TEASER (29:30–31:00)

[CAMERA: Full face camera]

Aaj humne **Zone 2 (`ep-02-dvc-features`)** master kiya:
- Single-owner `dvc.yaml` DAG + `dvc.lock` smart caching,
- Live proof ki unchanged stages aur hyperparameter edits data validation ko skip karte hain,
- Leak-free `ColumnTransformer` + `Pipeline` with unseen-category safety and `remainder="drop"`.

**Agle Episode (Episode 3 – `ep-03-optuna-mlflow`)** mein humara actual ML showdown shuru hoga!
- Hum **DummyClassifier ka ~73.46% Accuracy Trap (0% Recall!)** live expose karenge,
- **Optuna TPE + LightGBM** tune karenge,
- **OOF Threshold Policy** (`target_recall: 0.65`, `min_precision: 0.45`), **Brier calibration**, **SHAP explainability**, aur **MLflow `@champion` promotion gate** build karenge!

Video ko **Like** kijiye, apna Quiz score **comment** kijiye, aur **Santosh Analytics** ko subscribe kar lijiye. Milte hain Episode 3 mein — **Happy Learning!**
