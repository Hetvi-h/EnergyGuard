"""
train_isolation_forest.py — Train a Stratified Bagged Isolation Forest Ensemble.

Builds a second, independent anomaly-detection signal addressing the "dark figure" problem
(undiscovered fraud sitting in the "clean" population).

Ensemble Specification:
- Stratified by fuel_type so e.g. a 1000MW hydro plant is compared to other hydro plants,
  preventing legacy mega-projects from mathematically dominating the anomaly scores.
- Within each fuel_type stratum (if size >= 5): 12 bagged IsolationForest models.
- If stratum size < 5: 1 model.
- Each model trained on a random 80% subsample (replacement disabled).
- contamination = 0.02 (~2% conservative estimate of undiscovered anomalies).
- Final anomaly_score averaged across all models in the stratum and min-max normalized to [0.0, 1.0].
"""

import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

_ML_DIR = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.dirname(_ML_DIR)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from ml.features import engineer_plant_features, FEATURE_COLS

_DATA_DIR = os.getenv("ENERGYGUARD_DATA_DIR", os.path.join(_ML_DIR, "..", "..", "data"))
REGISTRY_CSV = os.path.join(_DATA_DIR, "plant_master_registry.csv")
ENSEMBLE_PKL = os.path.join(_ML_DIR, "isolation_forest_ensemble.pkl")


def train_bagged_isolation_forest() -> dict:
    print(f"\n{'='*65}\n  EnergyGuard Stratified Bagged Isolation Forest Training\n{'='*65}")
    print(f"  Registry : {os.path.abspath(REGISTRY_CSV)}")
    
    plants = pd.read_csv(REGISTRY_CSV)
    print(f"  Loaded {len(plants)} total plants from registry")

    # Use shared feature engineering module (fit_encoders=True)
    plants_feat, feature_cols, le_dict = engineer_plant_features(plants, fit_encoders=True)
    plants['fuel_type_str'] = plants['fuel_type'].fillna('Unknown')
    
    stratified_ensemble = {}
    fuel_types = plants['fuel_type_str'].unique()
    
    for ft in fuel_types:
        idx = plants['fuel_type_str'] == ft
        X_stratum = plants_feat[feature_cols].values[idx].astype(float)
        
        models = []
        n_samples = max(2, int(len(X_stratum) * 0.8))
        
        if len(X_stratum) < 5:
            print(f"  {ft}: Only {len(X_stratum)} plants. Skipping bagging, training single model.")
            clf = IsolationForest(n_estimators=100, contamination=0.02, random_state=42, n_jobs=1)
            clf.fit(X_stratum)
            models = [clf]
        else:
            print(f"  {ft}: {len(X_stratum)} plants. Training 12 bagged models (subsample size={n_samples})...")
            for seed in range(42, 54):
                clf = IsolationForest(
                    n_estimators=100,
                    max_samples=n_samples,
                    contamination=0.02,
                    random_state=seed,
                    n_jobs=1
                )
                clf.fit(X_stratum)
                models.append(clf)
        
        # Compute scores for normalization
        raw_list = []
        for model in models:
            raw_list.append(-model.decision_function(X_stratum))
        avg_raw = np.mean(raw_list, axis=0)
        
        min_score = float(np.min(avg_raw))
        max_score = float(np.max(avg_raw))
        if max_score == min_score:
            max_score = min_score + 1e-6
            
        p98_score = float(np.percentile(avg_raw, 98.0))
        p90_score = float(np.percentile(avg_raw, 90.0))
        
        stratified_ensemble[ft] = {
            "models": models,
            "min_score": min_score,
            "max_score": max_score,
            "p98_score": p98_score,
            "p90_score": p90_score,
            "features": feature_cols,
        }

    with open(ENSEMBLE_PKL, "wb") as f:
        pickle.dump(stratified_ensemble, f)
    
    print(f"\n  Saved Stratified Ensemble to: {os.path.abspath(ENSEMBLE_PKL)}")
    print(f"{'='*65}\n")
    return stratified_ensemble


if __name__ == "__main__":
    train_bagged_isolation_forest()
