# EnergyGuard XGBoost Fraud Triage Model — Model Card

**Model Version:** `xgb_v1` (July 2026)  
**Algorithm:** XGBoost Classifier (`n_estimators=200`, `max_depth=4`, `learning_rate=0.05`, `GroupKFold` grouped by physical site cluster)  
**Trained Features (`n=10`):** `fuel_type_enc`, `state_enc`, `capacity_mw`, `age_years`, `owner_anomaly`, `has_wiki`, `is_large_plant`, `owner_rate_in_peer_group`, `capacity_near_eia_threshold`, `nearby_shared_owner_count`.

---

## 1. What This Model Is (And Is Not)
* **What it is:** A **registry-metadata anomaly triage signal** designed to rank power plants by metadata suspiciousness and prioritize investigation order.
* **What it is NOT:** A **fraud verdict system or standalone evidence of legal guilt.** A high score indicates structural anomalies (such as missing independent documentation, capacity near central regulatory thresholds, or dense same-owner clustering), which warrant human investigation.

---

## 2. Training Data & Known Limitations
* **Registry Volume:** 4,584 total Indian power plants (`GEM_Solar`, `GEM_Wind`, `GEM_Hydro`, `GEM_Bio`, `WRI`, and `fraud_case_verified_addition`).
* **Confirmed Positive Labels (`n=51`):** Court- and regulator-verified fraud cases (39 training cases across 50 physical clusters, plus 12 sub-plot records).
* **Sample Size & Cluster Limitations:** Because positive cases (`n=51`, `1.1%`) are small and physically clustered, the model is trained with `GroupKFold(n_splits=5)` where all sub-plots of a single physical site (e.g., Bhadla, Pavagada, Ananthapuramu) are assigned to the exact same fold to prevent sub-plot memorization.
* **Geographic Overrepresentation:** Small-hydro projects in Karnataka (`Kagneri`, `Perla`, `Shemburi`, `Kasol`, etc.) make up a significant portion of our verified cases. When evaluating unseen states or technologies, performance depends heavily on whether the fraud exhibits structural metadata anomalies.

---

## 3. Known Blind Spot: Invisible Financial / Billing Fraud
The model only evaluates physical and administrative registry metadata (`capacity_mw`, `owner`, `commissioning_year`, `fuel_type`, `state`, `wiki_url`).
* **What it catches:** Projects with missing public verification (`has_wiki=0`), capacity deliberately sized to evade environmental impact assessments (`capacity_near_eia_threshold=1`, `20-24.99 MW`), or shared-owner clustering (`nearby_shared_owner_count > 0`).
* **What it CANNOT catch:** Fraud committed purely at the **financial, tariff, or billing layer** on well-documented power plants (e.g., Bhadla Avaada / Aditya Birla, Rewa Ultra Mega Solar). When evaluated on metadata alone without regional training memorization, these plants correctly score LOW/MEDIUM (`0.01 to 0.30`) because their physical and registration records are clean. This is the expected and defensible behavior of a registry anomaly detector.

---

## 4. Actual Measured Performance (State Holdout Audit)

All holdout numbers below are produced by `python -m ml.model_diagnostics --action holdout --state <STATE>`, which trains a fresh XGBoost model on all data *except* the named state, then evaluates on that state only. Classification threshold is XGBoost's default 0.50 (`model.predict()`). Random seed = 42. Feature set = 10 columns (no leaked features).

| Holdout State | Test Plants | Fraud in Test | Precision | Recall | F1 | AUC | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Gujarat** | 581 | 4 | **0.571** | **1.000** | **0.727** | **1.000** | Catches all 4 undocumented solar/biomass claims. 3 Khavda false positives. |
| **Maharashtra** | 404 | 3 | **1.000** | **0.667** | **0.800** | **0.777** | Catches Dondaicha + BGPPL. Misses Dhule/Sakri (has GEM.wiki page → scores LOW). |
| **Karnataka** | 501 | 15 | **0.171** | **0.867** | **0.286** | **0.915** | Catches 13/15 fraud cases. Low precision from flagging ~60 undocumented Karnataka solar farms. |
| **Rajasthan** | 414 | 12 | **0.000\*** | **0.000\*** | **0.000\*** | **0.924** | \*All 12 are Bhadla sub-plots: financial/tariff fraud invisible in metadata. Scores 0.01–0.30 when state is held out. |

**Interpretation of Karnataka precision (0.171):** The model flags ~76 Karnataka plants above the 0.50 threshold, of which 13 are confirmed fraud. The remaining ~63 false positives are overwhelmingly small undocumented solar farms without Wikipedia/GEM pages — structurally identical to real fraud cases in the metadata. This is the model correctly identifying the *same metadata pattern* (no public documentation), not a bug. The practical question is whether those 63 plants deserve a manual spot-check, which is exactly the triage use case.

**Random Seed Stability (`seeds = 42, 7, 21, 99, 2026`):** `has_wiki` was the #1 feature in 4/5 seeds and #2 in 1/5. Karnataka holdout AUC was stable at `0.874 – 0.889` across all seeds (measured with the identical methodology from test_seeds.py; absolute precision/recall numbers vary slightly due to minor feature engineering differences between scripts, but rankings and AUC are stable).

---

## 5. Threshold Calibration & Recommended Usage

The current code in `fraud_scorer.py` uses threshold cutoffs: `LOW < 0.30`, `MEDIUM 0.30–0.55`, `HIGH 0.55–0.75`, `CRITICAL ≥ 0.75`. These were set as initial defaults and have **not** been formally calibrated against the trained model's score distribution.

**Actual score distribution (all 4,584 plants):**

| Percentile | Score |
| :---: | :---: |
| 50th | 0.0025 |
| 75th | 0.0095 |
| 90th | 0.0464 |
| 95th | 0.1721 |
| 98th | 0.6042 |
| 99th | 0.8933 |

**Fraud vs Legitimate separation:** All 51 confirmed fraud cases score ≥ 0.6042. Legitimate median is 0.0024. The gap between the 95th percentile (0.1721) and 98th percentile (0.6042) is where scores transition from "single minor anomaly" to "multiple structural anomalies matching known fraud patterns."

**Current tier counts (old cutoffs in `fraud_scorer.py`):**
* LOW (< 0.30): 4,454 plants (97.2%)
* MEDIUM (0.30 – 0.55): 36 plants (0.8%)
* HIGH (0.55 – 0.75): 22 plants (0.5%)
* CRITICAL (≥ 0.75): 72 plants (1.6%)

**Note on threshold consistency:** The holdout metrics in Section 4 use threshold = 0.50 (XGBoost default for binary predictions). The tier cutoffs in `fraud_scorer.py` are separate from this — they label the continuous score into risk categories for the UI, not for computing precision/recall. If the cutoffs are revised in the future, the holdout metrics should be re-evaluated at the new threshold.

**Operational Rule:** Never take automated action based solely on `fraud_score`. Always cross-reference SHAP drivers (`top_risk_factors`) and corporate financial filings before issuing audit notices.

---

## 6. Dual-Signal Architecture & Unsupervised Anomaly Detection

To combat the "dark figure" problem (undiscovered fraud that exists within the unlabeled/clean population) and to filter out demographic false positives, the system implements a **Bagged Isolation Forest Ensemble** as a second, independent signal.

**Architecture:**
* **Per-Fuel-Type Stratification:** Models are trained separately for each `fuel_type` (Solar, Hydro, Wind, etc.). This ensures that plants are only compared against their own technology peers, preventing massive legacy hydro dams from mathematically crowding out subtle anomalies in solar/wind.
* **Bagging:** Within each fuel type, an ensemble of 12 `IsolationForest` models is trained on random 80% subsamples to prevent individual outliers from dictating tree splits. 
* **Signal Disagreement UI:** When XGBoost scores a plant HIGH but the Isolation Forest scores it LOW (statistically normal for its peer group), the UI flags a **Likely Demographic False Positive**. Conversely, if XGBoost is LOW but the plant is in the Top 2% of anomalous Isolation Forest scores, a **Novel Anomaly Detected** banner appears.

**Known Residual Limitation (Legacy Infrastructure):**
Even with per-fuel-type stratification, the Isolation Forest operates by finding mathematical variance. Therefore, the absolute largest and oldest infrastructure projects (e.g., 1000+ MW dams from the 1960s) will always fall into the extreme tail of their stratum's distribution. 
* **Mitigation (UI Suppression Rule):** The system uses a deterministic suppression rule to filter out these known benign scale-outliers. Any plant with `capacity_mw > 500`, `commissioning_year < 2010`, `has_wiki == 1`, and a registered owner will trigger a neutral **Legacy Infrastructure** note instead of an anomaly warning.
