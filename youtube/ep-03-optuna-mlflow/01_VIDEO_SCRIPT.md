# Episode 3: Build an End-to-End MLOps Project | Optuna Tuning, OOF Threshold Policy, SHAP & MLflow `@champion` Gate

**Series:** End-to-End Telco Churn MLOps  
**Channel:** Santosh Analytics  
**Episode:** 03 – Optuna, LightGBM, OOF Threshold, SHAP & MLflow Registry (`ep-03-optuna-mlflow`)  
**Target duration:** 37–42 minutes  
**🤔 Kyun? boxes:** Har major step ke baad ek short "why" explanation (blockquote). Video lamba lage toh har box self-contained hai — shorten ya skip kar sakte hain. *(Part timestamps neeche purane hain; recording ke baad update kijiye.)*  
**Language:** Hinglish (English technical terminology)  
**Audience:** Data Analysts, Data Scientists, ML Engineers and aspiring MLOps Engineers  
**Production Setup:** Windows 11 · OBS Studio · DaVinci Resolve Free · Kreo Owl 4K Pro · Hollyland Lark A1

---

# PART 1 – INTRODUCTION & HOOK (0:00–2:30)

[VISUAL: Flash DummyClassifier 73.46% Accuracy vs 0.00% Recall warning card + Optuna LightGBM PR-AUC 0.6596 + SHAP bar chart + MLflow `@champion` badge.]

**VOICEOVER:**

Namaste dosto! Welcome back to **Santosh Analytics** aur **Telco Churn MLOps** ke **Episode 3** mein!

Aaj ka episode har aspiring Data Scientist aur ML Engineer ke liye **game-changer** hone wala hai.

Imagine karo: ek candidate interview mein bolta hai — *"Sir, maine churn prediction model banaya, 73.5% accuracy aayi!"*

Interviewer sirf ek sawaal poochta hai — **"Churn Recall kitna tha?"**

Aur answer hota hai — **0%!** Kyunki ek dumb model jo har customer ko "No Churn" bol de, woh bhi is dataset par **73.46% accuracy** le aata hai!

Aaj ke Episode 3 mein hum sirf model train nahi karenge — hum **production-grade ML modeling aur governance** build karenge:

1. **Baseline Showdown:** `DummyClassifier` (73.46% accuracy trap!) → Balanced `LogisticRegression` → Optuna-tuned `LightGBM`.
2. **OOF Threshold Policy (Anti-Gaming):** Hardcoded `0.50` ko goodbye — threshold strictly **out-of-fold (OOF)** validation predictions par fit hoga with `target_recall: 0.65` AND `min_precision: 0.45`.
3. **Explainability, Calibration & Fairness:** Global **SHAP** bar plot, **Brier score** calibration curve, illustrative retention economics, aur `Contract` / `SeniorCitizen` slice audit.
4. **MLflow Model Registry & `@champion` Gate:** Weak model kabhi production ko overwrite nahi kar sakta — woh automatically `@challenger` mein hold ho jaata hai!

[VISUAL: Display Episode 3 Title Card]

**Episode 3: Optuna, OOF Threshold, SHAP & MLflow `@champion` – Let's build it!**

---

# PART 2 – THE ACCURACY TRAP & OOF THRESHOLD POLICY (2:30–6:30)

[SCREEN: Open `youtube/ep-03-optuna-mlflow/04_interactive_oof_threshold_and_gate_visualizer.html` View 1 (`1`)]

Sabse pehle samajhte hain ki hum **PR-AUC (Average Precision)** aur **OOF Threshold Policy** kyun use kar rahe hain.

Humare Telco dataset mein sirf **26.54%** customers churn karte hain.

[IN INTERACTIVE HTML: Click "Show 73.5% Dummy Accuracy Trap", then drag threshold slider down to `0.10` and up to `0.5124`]

Dekhiye do extreme traps:
- **Trap 1 (High Threshold / Dummy):** Agar threshold bohot high ho ya model sabko "Stay" bole, toh Accuracy 73.5% dikhti hai, lekin **Recall 0%** hota hai — company ek bhi churner ko nahi bacha paati!
- **Trap 2 (Degenerate Low Threshold — Gaming Recall):** Agar koi threshold `0.05` rakh de, toh **Recall 99%** ho jaayega — lekin Precision gir kar ~27% reh jaayegi! Company har loyal customer ko discount bhej kar apna budget jala degi!

Isliye humne `params.yaml` mein **koi static `0.50` threshold nahi rakha** — balki ek **policy** define ki hai:
- `target_recall: 0.65`
- `min_precision: 0.45` (anti-gaming floor!)
- `fallback_threshold: 0.50`

Aur sabse important rule: **Yeh threshold kabhi holdout `test.parquet` par select nahi hota!** Ye strictly training split ke **5-fold Out-Of-Fold (OOF)** predictions par fit hota hai, aur winning cutoff (`0.5124`) MLflow model metadata ke saath save ho jaata hai!

> **🤔 Kyun PR-AUC, accuracy kyun nahi?**
> - Accuracy majority class (Stay) se dominate hoti hai — Dummy ne bina kuch seekhe 73% le liya. PR-AUC sirf yeh dekhta hai ki model **churners ko kitna achha pakadta hai**, jo business ka asli sawaal hai.
> - PR-AUC threshold-independent hai — yeh model ki *ranking* quality naapta hai. Threshold hum baad mein alag se, business rule ke hisaab se choose karte hain.
>
> **🤔 Kyun `0.65` recall aur `0.45` precision?**
> - Ye **business decisions** hain, maths nahi: "Kam se kam ~2/3 churners pakdo" aur "Har 100 offers mein se kam se kam 45 asli churners ko jaayein, taaki budget waste na ho." Company badlegi toh ye numbers `params.yaml` mein badal do — code nahi.
>
> **🤔 Kyun OOF predictions?**
> - Threshold choose karne ke liye humein aise probabilities chahiye jo model ne *bina dekhe* rows par di hon. Training rows par model overconfident hota hai; test set ko hum chhoo nahi sakte. OOF mein har row ka prediction us model se aata hai jisne woh row training mein nahi dekhi — honest probabilities, aur test set seal rehta hai.
> - **Kyun valid options mein se highest F1?** Dono floors pass karne wale kai thresholds ho sakte hain; F1 unmein se recall aur precision ka sabse balanced point chunta hai.

---

# PART 3 – OPTUNA TPE TUNING WITH ZERO LEAKAGE (6:30–11:00)

[SCREEN: Open `src/telco_churn/models/tune.py` and `threshold.py` in VS Code]

Chaliye `tune.py` ko dekhte hain — sirf ~150 lines, crystal clear:

1. **Strictly `train.parquet` only:** Notice kijiye `tune.py` kabhi `test.parquet` read hi nahi karta!
2. **Optuna TPE Sampler (seed=42):** 25 trials (`timeout_sec: 180`), jo aapke laptop CPU par lagbhag ~45 seconds mein complete ho jaate hain. Same seed = same result, har baar!
3. **Class Weighting:** Hum `scale_pos_weight` tune karte hain taaki imbalanced churn class ko proper weight mile aur `target_recall: 0.65` genuinely reachable ho.
4. **Leak-Free 5-Fold CV:** Har trial mein `_compute_oof_probs()` har fold ke andar ek fresh `build_model_pipeline(LGBMClassifier(...))` fit karta hai.
5. **Nested MLflow Runs:** Har Optuna trial ek nested MLflow child run mein log hota hai (`trial-00` .. `trial-24`), aur winning hyperparameters + OOF threshold `reports/best_params.json` mein save hote hain!

Chaliye PowerShell par `tune` stage chalate hain (Windows Matplotlib cache tip ke saath):

```powershell
$env:MPLCONFIGDIR = ".dvc/tmp/mpl"
uv run python -m telco_churn.models.tune
```

Verified output:
```text
[tune] Best OOF PR-AUC=0.6600 | OOF threshold=0.5124 (recall=0.7512, precision=0.5543)
```

Dekhiye — OOF par **PR-AUC 0.6600**, **Recall 75.12%**, **Precision 55.43%** at **`threshold = 0.5124`**!

> **🤔 Kyun ye choices?**
> - **Kyun LightGBM?** Tabular data (rows + columns) par gradient-boosted trees aksar best performers hote hain, non-linear patterns (jaise "low tenure *aur* fiber optic") khud seekh lete hain, aur CPU par fast chalte hain.
> - **Kyun Optuna, GridSearch kyun nahi?** GridSearch har combination blindly try karta hai — 8 hyperparameters ke saath lakhon combinations! Optuna ka TPE pichhle trials se seekhta hai aur promising area mein search karta hai. 25 smart trials, hazaaron blind trials se behtar.
> - **Kyun sirf 25 trials?** Laptop par ~45 seconds. Zyada trials se thoda gain milta, lekin seekhne wale ke liye fast feedback zyada keemti hai. `params.yaml` mein badal sakte ho.
> - **Kyun `scale_pos_weight` tune kiya?** Churners kam hain (~1 churner har 3 stayers par). Ye weight model ko bolta hai "churner ko miss karna zyada mehenga hai" — bina iske model "sab Stay" ki taraf jhuk jaata.
> - **Kyun har trial MLflow mein log?** Kal koi poochhe "kaunse settings try kiye the?" — answer UI mein hai, kisi ki memory mein nahi.
> - **Kyun result `best_params.json` mein?** `train.py` alag stage hai — woh tuning dobara chalaye bina winning settings padh leta hai. DVC is file ko track karta hai, toh tuning badli toh hi training dobara chalegi.

---

# PART 4 – HOLDOUT EVALUATION ONCE: DUMMY vs LOGREG vs LIGHTGBM (11:00–16:00)

[SCREEN: Open `src/telco_churn/models/train.py` + PowerShell]

Ab aata hai moment of truth! `train.py` untouched 20% `test.parquet` ko **sirf ek baar** evaluate karta hai aur teeno models ko head-to-head compare karta hai:

1. `DummyClassifier(strategy="most_frequent")`
2. `LogisticRegression(class_weight="balanced")`
3. Optuna-tuned `LGBMClassifier` (using the OOF `threshold = 0.5124`)

Chaliye run karte hain:

```powershell
uv run python -m telco_churn.models.train
```

[SCREEN: Zoom into terminal results]
```text
[train] Dummy acc=73.46% (recall=0.00%) | LogReg PR-AUC=0.6406 | LightGBM PR-AUC=0.6596, Recall=0.7540, Precision=0.5402 @ thr=0.5124
```

Look at that progression:
- **Dummy:** `73.46%` accuracy, **`0.00%` recall**, `PR-AUC = 0.2654` — Accuracy Trap exposed!
- **Balanced LogReg:** `PR-AUC = 0.6406` — solid interpretable baseline!
- **Optuna LightGBM:** **`PR-AUC = 0.6596`**, **`ROC-AUC = 0.8446`**, **`Recall = 75.40%`**, **`Precision = 54.02%`**, **`F1 = 0.6295`**!

Aur saath hi `train.py` ne 5 production artifacts generate kiye:
- `reports/evaluation/metrics.json` (saare metrics + Brier score + illustrative retention economics)
- `reports/evaluation/confusion_matrix.png`
- `reports/evaluation/threshold_curve.png` (explicitly labeled **Holdout Diagnostic**!)
- `reports/evaluation/calibration_curve.png` (Brier score reliability check)
- `reports/evaluation/shap.png` (global SHAP top drivers)
- `reports/evaluation/slice_audit.json` (`Contract` & `SeniorCitizen` fairness audit)
- `reports/monitoring/reference.parquet` (Episode 6 drift baseline!)

> **🤔 Kyun teen models, seedha LightGBM kyun nahi?**
> - **Dummy** batata hai "zero effort" ka score kya hai — isse neeche aaye toh model bekaar hai.
> - **LogisticRegression** ek simple, samajhne mein aasaan baseline hai. Agar fancy LightGBM isse sirf thoda hi behtar ho (yahan `0.6596` vs `0.6406`), toh aapko soachna chahiye ki extra complexity worth hai ya nahi. Bina baseline ke aap ye sawaal pooch hi nahi sakte!
>
> **🤔 Kyun test set sirf *ek baar*?**
> - Agar aap baar-baar test par check karke model badalte raho, toh dheere-dheere aap test set ke liye hi model tune kar dete ho — aur production mein score gir jaata hai. Ek baar = honest final score.
>
> **🤔 Kyun itne saare artifacts?**
> - Har file ek alag sawaal ka jawab hai: `metrics.json` (kitna achha?), confusion matrix (kahan galat?), SHAP (kyun?), slice audit (sabke liye fair?), `reference.parquet` (Episode 6 mein "normal" kaisa dikhta tha?). Files mein hone se DVC aur CML (Episode 5) unhe automatically compare aur PR par dikha sakte hain.

---

# PART 5 – SHAP, CALIBRATION & SLICE FAIRNESS AUDIT (16:00–20:30)

[SCREEN: Open `reports/evaluation/shap.png`, `threshold_curve.png`, `calibration_curve.png`, and `reports/evaluation/slice_audit.json`]

Chaliye har diagnostic plot ko stakeholder ki nazar se dekhte hain:

1. **Global SHAP Bar Plot (`shap.png`):**
   - Top churn drivers hain: `Contract_Month-to-month`, `OnlineSecurity_No`, `tenure`, `MonthlyCharges`, aur `TechSupport_No`.
   - Yaad rakhiye: SHAP feature attribution dikhata hai — **correlation/contribution, causality nahi**! Episode 4 mein hum FastAPI ke through har individual customer ke liye **local SHAP explanations** bhi return karenge.
2. **Holdout Diagnostic Threshold Curve (`threshold_curve.png`):**
   - Clearly labeled hai **"Holdout Diagnostic (OOF Threshold=0.51)"** — hum is chart ko dekh kar threshold change **nahi** karte, sirf verify karte hain ki OOF cutoff holdout par bhi healthy operating point par hai.
3. **Probability Calibration (`calibration_curve.png`):**
   - Humne **Brier score** calculate kiya hai aur document kiya hai ki probabilities raw class-weighted LightGBM scores hain (not post-hoc Platt calibrated in v1).
4. **Slice Fairness Audit (`slice_audit.json`):**
   - Humne `gender` aur `SeniorCitizen` ko training features se bahar rakha, **lekin** sirf column drop karna fairness ki guarantee nahi hoti (proxy variables exist karte hain!).
   - Isliye hum `Contract` aur `SeniorCitizen` par **count, positives, recall, precision, aur FPR** audit karte hain! Dekhiye `Two year` contracts mein positive churners bohot kam hote hain — isliye positive counts dikhana bohot zaroori hai.

> **🤔 Kyun ye teeno checks?**
> - **SHAP kyun?** Business team "model ne ye customer HIGH kyun bola?" poochhegi. Bina explanation ke koi model par bharosa nahi karega. Aur SHAP debugging mein bhi help karta hai — agar `customerID` jaisa bekaar feature top par aaye, toh kuch gadbad hai.
> - **Calibration kyun?** Hum probability se risk bands (LOW/MEDIUM/HIGH) banate hain. Agar model "0.8" bolta hai lekin asal mein sirf 50% aise customers churn karte hain, toh bands gumraah karenge. Brier score aur curve yeh honestly dikhate hain.
> - **Slice audit kyun?** Overall 75% recall achha lagta hai, lekin ho sakta hai ek group (jaise senior citizens) ke liye recall bohot kam ho. Average sab kuch chhupa deta hai — slices sach dikhate hain.

---

# PART 6 – MLFLOW REGISTRY & `@champion` PROMOTION GATE (20:30–25:00)

[SCREEN: Open `youtube/ep-03-optuna-mlflow/04_interactive_oof_threshold_and_gate_visualizer.html` View 2 (`2`), then `src/telco_churn/models/register.py`]

Ab aata hai MLOps Governance ka dil: **Promotion Gate (`register.py`)**!

Har baar jab naya candidate model train hota hai, `register.py` 4 strict rules check karta hai (`params.yaml -> promotion`):
1. `pr_auc >= 0.63`
2. `recall >= 0.65`
3. `precision >= 0.45`
4. Agar pehle se koi `@champion` exist karta hai, toh naya model usse kam se kam **`+0.005` PR-AUC** behtar hona chahiye!

- Agar saare gates **PASS** hue → model version ko **`@champion`** alias milta hai!
- Agar ek bhi gate **FAIL** hua → model **`@challenger`** ban jaata hai aur production ka **`@champion` bilkul safe** rehta hai!

Chaliye `register` stage chalate hain (ya poora `dvc repro`!):

```powershell
uv run python -m telco_churn.models.register
```

Verified output:
```text
[register] Registered telco-churn-classifier v1 -> @champion (prev champion=None, gate_passed=True, reasons=[])
```

Ab ek mazedaar experiment: bina kuch badle `train` aur `register` **dobara** chalaiye. Naya version `v2` banega — lekin same data, same seed = same score (`0.6596`), jo `0.6596 + 0.005` ko beat nahi karta:
```text
[register] Registered telco-churn-classifier v2 -> @challenger (prev champion=1, gate_passed=False, reasons=['PR-AUC 0.6596 did not beat @champion 0.6596 + 0.005'])
```
Gate ne bilkul sahi kiya — koi improvement nahi, toh production nahi badla!

> **🤔 Kyun MLflow Registry, simple `model.pkl` save kyun nahi?**
> - `model.pkl` file ke saath ye jaankari nahi hoti: kis data, kis code, kin settings se bana; uske metrics kya the; production mein kaunsa chal raha hai. Registry har version ko number deta hai, uske run (params, metrics, plots) se jodta hai, aur `@champion` jaisa label lagata hai.
> - **Kyun alias (`@champion`)?** Alias ek "pointer" hai. Rollback = pointer ko purane version par move karna — koi file copy-paste nahi.
> - **Kyun `+0.005` improvement rule?** Har retraining mein score thoda upar-neeche hota hai (noise). Bina is rule ke, `0.6597` wala model bhi production le leta — bina kisi asli fayde ke risk. Upar wala `v2` example yahi dikhata hai.
> - **Kyun threshold MLflow *tag* mein?** API model ke saath uska threshold bhi padhta hai — model v2 aur threshold v1 ka mismatch possible hi nahi.
> - **Kyun `MODEL_CARD.md` auto-generate?** Haath se likhe docs hafte bhar mein purane ho jaate hain. Har registration par khud update hone wala card hamesha sach bolta hai.

Aur dekhiye `docs/MODEL_CARD.md` automatically update ho gaya hai! Ab test karte hain humara immutable version resolver jo Episode 5 CD use karega:

```powershell
uv run python -m telco_churn.models.register --resolve-champion
# Output: 1
```

> **🤔 Kyun `@champion` ko number (`1`) mein badalna?**
> - `@champion` kabhi bhi badal sakta hai — koi naya model promote hua aur alias move ho gaya. Agar server seedha `@champion` load kare, toh agli restart par *bina bataye* naya model aa jaayega. Number (`MODEL_VERSION=1`) kabhi nahi badalta — aapko hamesha pata hai production mein exact kya chal raha hai.

---

# PART 7 – EXPLORING MLFLOW UI & AUTOMATED TESTS (25:00–28:00)

[SCREEN: PowerShell + Chrome showing MLflow UI at `http://127.0.0.1:5000`]

Chaliye local MLflow UI open karke nested Optuna runs, metrics, SHAP plot, aur `@champion` alias live dekhte hain:

```powershell
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000
```

> **🤔 Kyun local SQLite (`mlflow.db`)?** Koi server ya account nahi chahiye — ek file mein saara experiment history. Seekhne ke liye perfect. Team ke liye wahi code DagsHub ke remote MLflow par chalta hai — bas `MLFLOW_TRACKING_URI` (aur DagsHub username/token) env vars set karo, code nahi badalta.

Ab ek naye terminal mein humare Episode 3 unit & integration tests chalate hain — jismein ek full **local SQLite MLflow end-to-end test** bhi hai jo prove karta hai ki weak candidate `@champion` ko overwrite nahi kar sakta:

```powershell
uv run pytest tests/unit/test_threshold_and_eval.py tests/integration/test_training_smoke.py tests/integration/test_mlflow_registry_flow.py -v
```

---

# PART 8 – COMMON MISTAKES & WINDOWS 11 TROUBLESHOOTING (28:00–29:30)

[CAMERA: Full face -> On-screen callouts]

Chaar common mistakes jo beginners Episode 3 mein karte hain:
1. **Threshold ko `test.parquet` par tune karna:** Ye direct data leakage hai! Hamesha OOF training predictions par select kijiye.
2. **MLflow 3.x `skops` serialization error:** MLflow 3.18+ mein default `skops` serializer `numpy.dtype` ko reject kar sakta hai — humne `train.py` mein explicitly `serialization_format=mlflow.sklearn.SERIALIZATION_FORMAT_CLOUDPICKLE` set kiya hai taaki sklearn + LightGBM pipelines 100% smoothly log aur load hon!
3. **Windows par Matplotlib font-cache hang:** PowerShell mein `$env:MPLCONFIGDIR = ".dvc/tmp/mpl"` set karne se headless plots instant save hote hain.
4. **Mutable `@champion` ko directly production API mein hardcode karna:** Production mein hamesha `@champion` ko explicit integer `MODEL_VERSION` mein resolve karke serve kijiye (Episode 4 & 5!).

---

# PART 9 – 5 INTERACTIVE QUIZZES (29:30–31:30)

[CAMERA: Full face + Quiz cards]

Comment mein apna score out of 5 zaroor likhiye!

1. **Humne `params.yaml` mein static `classification_threshold: 0.50` kyun nahi rakha?**
   - Kyunki imbalanced datasets mein `0.50` suboptimal ho sakta hai; OOF threshold policy business constraints (`target_recall` + `min_precision`) ke hisaab se cutoff choose karti hai.
2. **`min_precision: 0.45` floor kyun zaroori hai?**
   - Taaki threshold selector `0.01` jaisa degenerate low threshold pick karke 100% recall "game" na kar le!
3. **`DummyClassifier` ne holdout par 73.46% accuracy laakar bhi fail kyun maana jaata hai?**
   - Kyunki uska Churn Recall **0.00%** hai — woh ek bhi churner detect nahi karta!
4. **Agar naya candidate model `PR-AUC = 0.661` laaye aur current `@champion` `0.6596` par hai (`min_improvement: 0.005`), toh kya hoga?**
   - Gate fail hoga (`+0.0014 < +0.005`), candidate `@challenger` banega, aur `@champion` safely `v1` par hi rahega!
5. **Global SHAP aur Local SHAP mein kya difference hai?**
   - Global SHAP batata hai poore dataset mein kaunse features sabse zyada impact karte hain; Local SHAP batata hai kisi **ek particular customer** ka churn score high ya low kyun aaya.

---

# PART 10 – PRACTICAL ASSIGNMENTS (31:30–32:30)

[SCREEN: Show `youtube/ep-03-optuna-mlflow/03_ASSIGNMENTS_AND_SOLUTIONS.md`]

Repo ke `youtube/ep-03-optuna-mlflow/03_ASSIGNMENTS_AND_SOLUTIONS.md` mein 3 hands-on challenges hain (hints + separate solutions ke saath):
1. `evaluate_promotion_gate()` ke liye ek unit test likhiye jo verify kare ki `precision = 0.40` (`< 0.45`) hone par strong PR-AUC ke bawajood promotion block hota hai.
2. `compute_business_impact()` ko threshold `0.30`, `0.5124`, aur `0.75` par run karke compare kijiye ki kis threshold par expected net retention benefit sabse zyada aata hai!
3. `reports/evaluation/metrics.json` aur `docs/MODEL_CARD.md` inspect karke identify kijiye ki `Contract=Month-to-month` vs `Contract=Two year` mein Recall ka gap kyun hai.

---

# PART 11 – SUMMARY & EPISODE 4 TEASER (32:30–34:00)

[CAMERA: Full face camera]

Aaj humne **Zone 3 (`ep-03-optuna-mlflow`)** complete kiya:
- 73.46% Dummy Accuracy Trap exposed vs Optuna LightGBM (`PR-AUC 0.6596`, `Recall 75.4%`, `Precision 54.0%`),
- Leak-free OOF threshold policy (`0.5124`) + Holdout diagnostic curve + Brier calibration + SHAP + Slice fairness audit,
- MLflow Model Registry `@champion` / `@challenger` promotion gate + auto-generated `docs/MODEL_CARD.md`!

**Agle Episode (Episode 4 – `ep-04-fastapi-docker`)** mein hum apne registered **`MODEL_VERSION=1`** model ko live **FastAPI** service aur **Streamlit 9-Field Risk Gauge UI** mein serve karenge — with fail-closed `/ready` (`503` without `MODEL_VERSION`), local SHAP explanations, batch CSV scoring, safe stdout JSON logs, aur multi-stage non-root Docker Compose!

Video ko **Like** kijiye, Quiz score **comment** kijiye, aur **Santosh Analytics** ko subscribe kar lijiye. Milte hain Episode 4 mein — **Happy Learning!**
