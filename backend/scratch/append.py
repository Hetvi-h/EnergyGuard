import sys

text = """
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
"""

with open('ml/MODEL_CARD.md', 'a', encoding='utf-8') as f:
    f.write(text)
