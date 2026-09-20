import os
import sys
import pickle
import numpy as np
import pandas as pd
from sklearn.ensemble import IsolationForest

sys.path.insert(0, '.')
from ml.features import engineer_plant_features
import xgboost as xgb

plants = pd.read_csv('../data/plant_master_registry.csv')
plants_feat, cols, _ = engineer_plant_features(plants, fit_encoders=True)
plants['fuel_type_str'] = plants['fuel_type'].fillna('Unknown')

# 1. Train Stratified Isolation Forests
print("Training stratified Isolation Forests by fuel_type...")
stratified_ensemble = {}

fuel_types = plants['fuel_type_str'].unique()
for ft in fuel_types:
    idx = plants['fuel_type_str'] == ft
    X_stratum = plants_feat[cols].values[idx].astype(float)
    
    # We will train 12 models per fuel type
    models = []
    n_samples = max(2, int(len(X_stratum) * 0.8))
    # If the stratum is too small, we just use all samples
    if len(X_stratum) < 5:
        print(f"  {ft}: Only {len(X_stratum)} plants. Skipping bagging, training single model.")
        clf = IsolationForest(n_estimators=100, contamination=0.02, random_state=42, n_jobs=1)
        clf.fit(X_stratum)
        models = [clf]
    else:
        print(f"  {ft}: {len(X_stratum)} plants. Training 12 bagged models.")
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
        "p90_score": p90_score
    }

# 2. Score all plants using their respective stratum
xgb_model = xgb.XGBClassifier()
xgb_model.load_model('ml/xgboost_fraud_model.json')
plants['xgb_score'] = xgb_model.predict_proba(plants_feat[cols].values.astype(float))[:, 1]

iso_norms = np.zeros(len(plants))
iso_raws = np.zeros(len(plants))

for ft in fuel_types:
    idx = plants['fuel_type_str'] == ft
    X_stratum = plants_feat[cols].values[idx].astype(float)
    ensemble = stratified_ensemble[ft]
    
    raw_list = []
    for model in ensemble['models']:
        raw_list.append(-model.decision_function(X_stratum))
    avg_raw = np.mean(raw_list, axis=0)
    
    norm = np.clip((avg_raw - ensemble['min_score']) / (ensemble['max_score'] - ensemble['min_score']), 0.0, 1.0)
    
    iso_raws[idx] = avg_raw
    iso_norms[idx] = norm

plants['iso_raw'] = iso_raws
plants['iso_norm'] = iso_norms

# 3. Find Top 2% threshold per fuel type and get tightened quadrant
print("\n--- Novel Anomaly Quadrant (Stratified Top 2%) ---")
plants['is_top2'] = False
for ft in fuel_types:
    idx = plants['fuel_type_str'] == ft
    p98_norm = float(np.percentile(plants.loc[idx, 'iso_norm'], 98.0))
    plants.loc[idx, 'is_top2'] = plants.loc[idx, 'iso_norm'] >= p98_norm

quad = plants[(plants['xgb_score'] < 0.55) & (plants['is_top2'])]
print(f"New count of plants in tightened quadrant: {len(quad)}")

sample = quad.sample(min(8, len(quad)), random_state=42)
print("\n--- 8 Random Samples from Stratified Top 2% ---")
for _, r in sample.iterrows():
    print(f"ID: {r['plant_id']}")
    print(f"Name: {r['plant_name']}")
    print(f"State: {r['state']}")
    print(f"Fuel Type: {r['fuel_type']}")
    print(f"Capacity (MW): {r['capacity_mw']}")
    print(f"Owner: {r.get('owner', 'N/A')}")
    print(f"Commissioning Year: {r.get('commissioning_year', 'N/A')}")
    print(f"XGB Score: {r['xgb_score']:.4f} | Iso Norm: {r['iso_norm']:.4f}")
    print("-" * 40)

# 4. Specifically re-test the 7 legacy hydro dams
legacy_ids = ['EG_03801', 'EG_03788', 'EG_03802', 'EG_03765', 'EG_03799', 'EG_03715', 'EG_04294']
print("\n--- Re-testing Legacy Hydro False Positives ---")
for pid in legacy_ids:
    r = plants[plants['plant_id'] == pid].iloc[0]
    p90_norm = float(np.percentile(plants.loc[plants['fuel_type_str'] == r['fuel_type_str'], 'iso_norm'], 90.0))
    risk = "HIGH/CRITICAL" if r['iso_norm'] >= p90_norm else "LOW/MEDIUM"
    is_top2_str = "YES" if r['is_top2'] else "NO"
    print(f"ID: {pid} | Name: {r['plant_name']} | Iso Norm: {r['iso_norm']:.4f} | Iso Risk: {risk} | Top 2%: {is_top2_str}")
