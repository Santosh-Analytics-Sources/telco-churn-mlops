# Episode 6 (Grand Finale): Build an End-to-End MLOps Project | 3-Tier Evidently Drift, Delayed Labels & Governed CT Loop

**Series:** End-to-End Telco Churn MLOps  
**Channel:** Santosh Analytics  
**Episode:** 06 – 3-Tier Monitoring & Closed-Loop Retraining (`ep-06-drift-loop`)  
**Target duration:** 35–40 minutes  
**🤔 Kyun? boxes:** Har major step ke baad ek short "why" explanation (blockquote). Video lamba lage toh har box self-contained hai — shorten ya skip kar sakte hain. *(Part timestamps neeche purane hain; recording ke baad update kijiye.)*  
**Language:** Hinglish (English technical terminology)  
**Audience:** Data Analysts, Data Scientists, ML Engineers and aspiring MLOps Engineers  
**Production Setup:** Windows 11 · OBS Studio · DaVinci Resolve Free · Kreo Owl 4K Pro · Hollyland Lark A1

---

# PART 1 – INTRODUCTION & HOOK (0:00–2:30)

[VISUAL: Quick montage — Green Clean Monitoring (`0/9 drifted, Recall 74.8%`) flipping to Red Drift Alert (`4/9 = 44.44% > 30%`, `Recall dropped 0.754 -> 0.4737`), opening Evidently `drift_report.html`, and `trigger_retrain.py` firing a GitHub Issue / CT workflow!]

**VOICEOVER:**

Namaste dosto! Welcome to the **Grand Finale — Episode 6** of our **End-to-End Telco Churn MLOps** series on **Santosh Analytics**!

Ab tak humne 5 episodes mein:
- **Ep 1:** `uv`, Pydantic, 9-feature contract, Split Pandera & Train-only EDA,
- **Ep 2:** DVC DAG caching & leak-free `ColumnTransformer`,
- **Ep 3:** Optuna LightGBM, OOF threshold, SHAP, Brier calibration & MLflow `@champion` gate,
- **Ep 4:** Fail-closed FastAPI (`503` without `MODEL_VERSION`), Streamlit 9-field UI & Multi-stage Docker,
- **Ep 5:** 3-Workflow GitHub Actions CI / CT / CD, `uv audit`, Trivy, CML & Render cloud deploy — sab build kar liya!

Lekin MLOps ka sabse bada truth ye hai: **Deployment end nahi, start hota hai!**

Suppose karo agle mahine telecom company ₹250 price hike kar deti hai, ya zyada customers Month-to-month aur Electronic check par shift ho jaate hain. Model ko koi exception nahi aayegi — `/predict` phir bhi `200 OK` deta rahega — **lekin model silently wrong predictions dene lagega!**

Aaj ke Grand Finale mein hum **3-Tier Monitoring** build karenge aur poora **Continuous Training loop close** karenge!

[VISUAL: Display Episode 6 Title Card]

**Episode 6: 3-Tier Evidently Drift Monitoring & Governed CT Loop – Let's close the loop!**

---

# PART 2 – THE 3-TIER MONITORING ARCHITECTURE (2:30–6:30)

[SCREEN: Open `youtube/ep-06-drift-loop/04_interactive_3tier_drift_loop_visualizer.html` View 1 (`1`)]

Bohot saare tutorials sirf ek generic drift script chala dete hain — aur do badi galtiyan karte hain:
1. Input features aur `predicted_probability` ko ek hi Evidently report mein mix kar dete hain (jisse drift math dilute ho jaata hai!).
2. Library ke default `drift_share` (0.50) par rely karte hain!

Humara **3-Tier Architecture** clean aur mathematically explicit hai:

- **Tier 1 — Input Data Drift (9 features ONLY):** `DataDriftPreset(drift_share=0.30)` explicitly pass hota hai strictly humare 9 input features par (`reference.parquet` vs `current.parquet`). Agar ≥ 30% features (3+ out of 9) drift karein → **Tier 1 Alert!**
- **Tier 2 — Prediction Drift (Separate Report):** Sirf `predicted_probability` column par alag drift check — taaki hum dekh sakein ki model ke output scores shift ho rahe hain ya nahi!
- **Tier 3 — Delayed-Label Performance (`performance.py`):** Telecom churn mein actual label turant nahi milta — woh ~30 din baad aata hai! Jab ~500 delayed actual labels aa jaate hain (`min_samples_for_evaluation: 100`), hum live `Recall`, `Precision`, `F1`, aur `PR-AUC` compute karte hain aur holdout Recall (`0.7540`) se compare karte hain. Agar **`recall_drop > 0.08`** → **Tier 3 Alert!**

> **🤔 Kyun teen tiers, ek kaafi kyun nahi?**
> - **Asli sach (Tier 3) late aata hai.** Customer ne churn kiya ya nahi, ye ~30 din baad pata chalta hai. Tab tak sirf intezaar karna matlab ek mahina galat predictions.
> - **Tier 1 aur 2 "early warning" hain** — inhe labels ki zaroorat nahi, ye *aaj* ke data se hi bata dete hain ki kuch badal raha hai. Lekin drift ka matlab hamesha "model kharab" nahi hota.
> - **Tier 3 confirm karta hai** ki badlav ne sach mein performance giraya ya nahi. Teeno milkar: jaldi warning + pakka saboot.
>
> **🤔 Kyun ye numbers aur ye files?**
> - **Kyun `drift_share=0.30`?** 9 features mein se 3 ya zyada drift = "kuch bada badla hai". Ek akela feature thoda hile toh alarm nahi bajna chahiye — warna team alerts ignore karna seekh jaati hai.
> - **Kyun `max_recall_drop: 0.08` aur `min_samples: 100`?** Thoda upar-neeche hona normal hai; 8 points se zyada girna serious hai. Aur 10–20 labels par recall bohot jhoolta hai — 100+ par hi bharosa karna chahiye. Dono business ke hisaab se `params.yaml` mein badal sakte ho.
> - **Kyun reference = holdout test set (`reference.parquet`)?** Ye woh data hai jis par model ko evaluate kiya gaya tha, aur isme model ke *asli* predictions bhi saved hain (training data par predictions overconfident hote). "Model ke time par duniya kaisi dikhti thi" ka sabse honest snapshot.
> - **Kyun Evidently?** Har column ke liye sahi statistical test (numbers ke liye alag, categories ke liye alag) khud chunta hai aur ek readable HTML report deta hai — humein statistics khud implement nahi karni padti.

---

# PART 3 – SCIENTIFIC HONESTY: CLEAN vs COVARIATE vs SYNTHETIC CONCEPT DRIFT (6:30–10:30)

[SCREEN: Open `src/telco_churn/monitoring/simulate_drift.py` in VS Code at 125% zoom]

Ek bohot important scientific distinction jo interviews mein aapko alag level par le jaayegi!

`simulate_drift.py` mein humne **3 separate modes** banaye hain:
1. **`--mode clean`:** Reference distribution se in-distribution sample (500 rows) — healthy production baseline!
2. **`--mode covariate`:** Sirf **4 correlated input features** shift hote hain (`MonthlyCharges` +$25, `Contract` → `Month-to-month`, `PaymentMethod` → `Electronic check`, `TotalCharges` recomputed), **original labels untouched rehte hain** — pure covariate shift demonstration!
3. **`--mode drift`:** Covariate shift + **explicitly documented synthetic concept-drift labels** (hypothetical scenario jahan previously low-risk customers churn karne lagte hain) taaki hum Tier 3 Recall drop alert logic ko end-to-end verify kar sakein!

*(Note: Production FastAPI mein `log_raw_features: false` hai; ye local Parquet files strictly Episode 6 simulation aur testing ke liye hain!)*

> **🤔 Kyun simulation, aur teen alag modes?**
> - Humare paas real production traffic nahi hai (aur ek mahina intezaar bhi nahi kar sakte). Simulation se hum *jaan-boojh kar* drift banate hain aur check karte hain ki alarms sahi waqt par bajte hain — jaise fire alarm ko test karne ke liye thoda dhuan.
> - **Kyun teen modes?** Har mode ek alag sawaal ka jawab hai: `clean` — "kya normal din par alarm *nahi* bajta?" (false alarms bhi utne hi bure hain). `covariate` — "inputs badle lekin model abhi bhi theek hai" (Tier 1 bajega, Tier 3 nahi). `drift` — "inputs bhi badle aur model ki performance bhi giri" (sab bajega).
> - **Kyun "synthetic" saaf likha?** Imaandari. Ye labels hum ne banaye hain, asli customers ne nahi — ise real-world result bata dena galat hota.

---

# PART 4 – CAMERA DEMO 1: CLEAN HEALTHY BASELINE (10:30–14:00)

[SCREEN: Windows Terminal (PowerShell) with PiP face in bottom-right]

Chaliye pehle **healthy production traffic (`--mode clean`)** test karte hain:

```powershell
$env:MPLCONFIGDIR = ".dvc/tmp/mpl"
uv run python -m telco_churn.monitoring.simulate_drift --mode clean
uv run python -m telco_churn.monitoring.drift
uv run python -m telco_churn.monitoring.performance
```

Verified output:
```text
[simulate:clean] Wrote reports\monitoring\current.parquet & reports\monitoring\delayed_labels.parquet (rows=500, avg_prob=0.3755)
[drift] Tier1 data_drift=False (0/9 = 0.00% vs thr 30%) | Tier2 pred_drift=False | retrain_recommended=False
[perf] n=500 | ref_recall=0.754 -> cur_recall=0.748 | drop=0.006 (max=0.08) | alert=False
```

Sab kuch green! `0/9` features drifted, no prediction drift, aur Recall drop sirf `0.006` (`< 0.08`).

> **🤔 Kyun pehle "clean" test?** Ek monitoring system jo normal din par bhi alarm bajaye, use team do hafte mein ignore karna shuru kar degi. Isliye pehle prove karte hain ki healthy data par sab chup rehta hai — tabhi drift wala alarm *bharosemand* hai.

---

# PART 5 – CAMERA DEMO 2: COVARIATE DRIFT vs FULL DRIFT + EVIDENTLY HTML (14:00–20:00)

[SCREEN: PowerShell + Chrome showing `reports/monitoring/drift_report.html`]

Pehle pure **covariate shift (`--mode covariate`)** dekhte hain:

```powershell
uv run python -m telco_churn.monitoring.simulate_drift --mode covariate
uv run python -m telco_churn.monitoring.drift
```

4 out of 9 features (`44.44% > 30%`) drift pakde gaye!

Ab full **`--mode drift`** (covariate + synthetic delayed-label concept drift) chalate hain:

```powershell
uv run python -m telco_churn.monitoring.simulate_drift --mode drift
uv run python -m telco_churn.monitoring.drift
uv run python -m telco_churn.monitoring.performance
```

[SCREEN: Zoom into terminal output!]
```text
[simulate:drift] Wrote reports\monitoring\current.parquet & reports\monitoring\delayed_labels.parquet (rows=500, avg_prob=0.5023)
[drift] Tier1 data_drift=True (4/9 = 44.44% vs thr 30%) | Tier2 pred_drift=True | retrain_recommended=True
[perf] n=500 | ref_recall=0.754 -> cur_recall=0.4737 | drop=0.2803 (max=0.08) | alert=True
```

Chaliye **Evidently AI HTML report** browser mein kholte hain:

```powershell
Start-Process reports\monitoring\drift_report.html
```

[SCREEN: Scroll through `drift_report.html` showing the 4 red drifted features — `MonthlyCharges`, `Contract`, `PaymentMethod`, `TotalCharges` — and 5 green stable features!]

---

# PART 6 – CLOSING THE GOVERNED CT LOOP (`trigger_retrain.py`) (20:00–24:00)

[SCREEN: Open `youtube/ep-06-drift-loop/04_interactive_3tier_drift_loop_visualizer.html` View 2 (`2`), then `src/telco_churn/monitoring/trigger_retrain.py` + PowerShell]

Ab sabse important question: **Alert aane ke BAAD kya hota hai?**

Blindly auto-deploy karna dangerous hota hai! Isliye humne **Human-in-the-Loop Governed CT** (`trigger_retrain.py`) banaya hai:

1. `drift_verdict.json` aur `perf_report.json` ko combine karke single verdict banata hai.
2. Har run ka timestamped record **`reports/monitoring/history.jsonl`** mein append karta hai (monitoring history!).
3. Alert hone par 2 governed options deta hai:
   - **`--create-issue`:** Automatically ek **GitHub Issue** open karta hai exact drift & Recall drop reasons ke saath — taaki ML Engineer review kare!
   - **`--dispatch`:** Directly **`.github/workflows/train.yml`** trigger karta hai via GitHub API, jo naya candidate train karke CML PR report banata hai — aur phir human approval ke baad `release.yml` deploy karta hai!

Chaliye dry-run chalate hain:

```powershell
uv run python -m telco_churn.monitoring.trigger_retrain
```

Output:
```text
[ct-loop] should_retrain=True | reasons=['Tier 1 data drift: 4/9 features drifted (44.4%)', 'Tier 2 prediction probability drift detected', 'Tier 3 delayed-label Recall drop 0.2803 > max 0.08']
[ct-loop] Dry-run mode. Use --create-issue or --dispatch to trigger CT.
```

**Loop closed!**

> **🤔 Kyun ye loop design?**
> - **Kyun auto-retrain + auto-deploy nahi?** Drift ka kaaran hamesha "duniya badal gayi" nahi hota — kabhi upstream data pipeline ka bug hota hai (jaise prices galti se 100 guna). Aise data par auto-retrain karoge toh model bug *seekh* lega aur chupchaap production mein chala jaayega. Insaan pehle kaaran check karta hai.
> - **Kyun default dry-run?** Script galti se chalne par GitHub par issues ki baarish ya training runs na ho jaayein. Asli action ke liye `--create-issue` ya `--dispatch` jaan-boojh kar likhna padta hai — **safe by default**.
> - **Kyun GitHub Issue, email kyun nahi?** Issue code ke saath rehta hai, assign ho sakta hai, discuss ho sakta hai, aur fix wale PR se link ho sakta hai. Email inbox mein kho jaata hai.
> - **Kyun `history.jsonl`?** Har check ka record — "drift kab shuru hua? kitni baar alert aaya?" ka jawab. JSONL (har line ek JSON) mein naya record bas end mein jodna hota hai, purani file dobara likhni nahi padti, aur pandas se ek line mein padh sakte ho.
> - **Aur ye loop poore series ko jodta hai:** alert → `train.yml` (Ep 5) → naya candidate + CML report → promotion gate (Ep 3) → insaan approve → `release.yml` (Ep 5) → naya `MODEL_VERSION` (Ep 4) → monitoring (Ep 6). Har episode ka kaam yahan kaam aata hai!

---

# PART 7 – FINAL FULL REPOSITORY TEST SUITE VICTORY RUN (24:00–26:30)

[SCREEN: PowerShell]

Chaliye poore 6-episode project ke saare quality gates aur tests ek saath run karte hain:

```powershell
uv run ruff check .
uv run ruff format --check .
uv run mypy src configs
uv run pytest -v
```

**38 out of 38 tests PASSED! 0 ruff errors! 0 mypy errors across 29 files!**

---

# PART 8 – COMMON MISTAKES & TROUBLESHOOTING (26:30–28:00)

[CAMERA: Full face -> On-screen callouts]

1. **Relying on Evidently default `drift_share=0.50`:** 9 features mein 4 shift hone par `44.4% < 50%` fail ho jaata! Hamesha `drift_share=0.30` explicitly `params.yaml` se pass kijiye.
2. **Mixing `predicted_probability` into the 9 input columns:** Prediction drift ko hamesha separate report mein rakhiye!
3. **Committing simulated alert JSONs to Git:** Humne `reports/monitoring/*.json`, `*.html`, `*.jsonl`, `*.parquet` ko `.gitignore` kiya hai taaki fresh clone par false alerts na dikhein.
4. **Evaluating delayed performance on 10 rows:** Hamesha `min_samples_for_evaluation: 100` guard rakhiye taaki noisy small batches false alarms na bajayein!

---

# PART 9 – 5 INTERACTIVE QUIZZES (28:00–29:45)

[CAMERA: Full face + Quiz cards]

1. **Humne `drift_share=0.30` explicitly `DataDriftPreset` ko kyun pass kiya?**
   - Taaki library ke default (`0.50`) par depend na karna pade aur 3+ out of 9 drifted features unambiguously Tier 1 alert trigger karein.
2. **Tier 1 (Data Drift) aur Tier 2 (Prediction Drift) ko separate reports mein kyun rakha?**
   - Taaki input drift share calculation output column ke saath mix hokar dilute na ho!
3. **Covariate Drift (`--mode covariate`) aur Concept Drift (`--mode drift`) mein kya difference hai?**
   - Covariate drift mein sirf input features `P(X)` badalte hain (`P(Y|X)` same); concept drift mein features aur target ka relationship `P(Y|X)` badal jaata hai!
4. **Agar `delayed_labels.parquet` mein sirf 40 rows hain (`min_samples_for_evaluation: 100`), toh `performance.py` kya karega?**
   - `status: "insufficient_samples"`, `alert_triggered: False` return karega — noisy false alarm avoid!
5. **Alert trigger hone par hum direct production auto-deploy ke bajaye Human-in-the-Loop CT kyun prefer karte hain?**
   - Taaki ML Engineer drift root cause (e.g., upstream pipeline bug vs real market shift) verify kare aur CML PR metrics dekh kar promotion approve kare!

---

# PART 10 – PRACTICAL ASSIGNMENTS (29:45–30:45)

[SCREEN: Show `youtube/ep-06-drift-loop/03_ASSIGNMENTS_AND_SOLUTIONS.md`]

3 final hands-on challenges in `youtube/ep-06-drift-loop/03_ASSIGNMENTS_AND_SOLUTIONS.md`:
1. `evaluate_drift()` ke saath `--mode covariate` run karke verify kijiye ki `drifted_features` mein exact 4 shifted features aate hain.
2. `reports/monitoring/history.jsonl` inspect kijiye aur dekhiye ki clean run ke baad drift run karne par 2 timestamped JSON lines append hoti hain.
3. `docs/MODEL_CARD.md` aur `docs/ARCHITECTURE.md` review karke apne resume/LinkedIn ke liye 3 strong MLOps bullet points draft kijiye!

---

# PART 11 – GRAND FINALE SERIES RECAP & WHAT'S NEXT (30:45–33:00)

[CAMERA: Full face camera + Quick flash of `04_interactive_architecture_diagram.html` All Zones (`0`)]

Dosto, **congratulations!!** Aapne scratch se ek **complete, portfolio-grade, production-governed MLOps system** apne Windows 11 laptop par build kar liya hai:

- **Ep 1:** `uv`, Pydantic v2, 9-feature contract, Split Pandera & Train-only EDA
- **Ep 2:** DVC DAG caching & leak-free `ColumnTransformer`
- **Ep 3:** Optuna LightGBM, OOF threshold policy, SHAP, Brier calibration & MLflow `@champion` gate
- **Ep 4:** Fail-closed FastAPI, Streamlit 9-field UI & Multi-stage non-root Docker
- **Ep 5:** 3-Workflow GitHub Actions CI / CT / CD, `uv audit`, Trivy, CML & Render cloud deploy
- **Ep 6:** 3-Tier Evidently Drift Monitoring, Delayed-Label Recall Check & Governed CT Loop!

Agar aapko ye 6-episode series valuable lagi, toh:
1. Repo ko **GitHub par Star** kijiye (`Santosh-Analytics-Sources/telco-churn-mlops`),
2. Apna final Quiz score + aapko Part 2 bonus episodes (**Kubernetes `bonus-k8s`** ya **Prometheus + Grafana `bonus-observability`**) chahiye ya nahi, **comment** mein zaroor bataiye,
3. Aur **Santosh Analytics** ko subscribe aur share kijiye!

Milte hain next series mein — **Happy Building & Happy Learning!**
