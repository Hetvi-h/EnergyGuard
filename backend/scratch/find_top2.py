import pandas as pd
import numpy as np
import sys
import pickle

sys.path.insert(0, '.')
from ml.features import engineer_plant_features
from ml.validate_isolation_forest import load_ensemble, score_ensemble
import xgboost as xgb

plants = pd.read_csv('../data/plant_master_registry.csv')
plants_feat, cols, _ = engineer_plant_features(plants, fit_encoders=True)
X = plants_feat[cols].values.astype(float)

ensemble = load_ensemble()
_, iso_norm = score_ensemble(X, ensemble)
plants['iso_norm'] = iso_norm

xgb_model = xgb.XGBClassifier()
xgb_model.load_model('ml/xgboost_fraud_model.json')
plants['xgb_score'] = xgb_model.predict_proba(X)[:, 1]

# Calculate top 2% threshold for iso_norm
top_2_thresh = np.percentile(plants['iso_norm'], 98.0)
print(f"Top 2% anomaly_score threshold: {top_2_thresh:.4f}")

# Find plants in the tightened quadrant
quad = plants[(plants['xgb_score'] < 0.55) & (plants['iso_norm'] >= top_2_thresh)]
print(f"Count of plants in tightened quadrant (Iso Top 2%, XGB < Medium): {len(quad)}")

# Sample 8 random plants (using a fixed seed for reproducible analysis)
sample = quad.sample(min(8, len(quad)), random_state=42)

print("\n--- 8 Random Samples ---")
for _, r in sample.iterrows():
    print(f"ID: {r['plant_id']}")
    print(f"Name: {r['plant_name']}")
    print(f"State: {r['state']}")
    print(f"Fuel Type: {r['fuel_type']}")
    print(f"Capacity (MW): {r['capacity_mw']}")
    print(f"Owner: {r.get('owner', 'N/A')}")
    print(f"Commissioning Year: {r.get('commissioning_year', 'N/A')}")
    print(f"XGB Score: {r['xgb_score']:.4f} | Iso Score: {r['iso_norm']:.4f}")
    print("-" * 40)

