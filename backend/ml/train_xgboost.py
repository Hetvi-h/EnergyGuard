#!/usr/bin/env python3
"""
train_xgboost.py — Train XGBoost fraud scoring model on the 4,554-plant registry.

Usage (run from backend/ directory with venv activated):
    python ml/train_xgboost.py

Outputs (saved in backend/ml/):
    xgboost_fraud_model.json   — XGBoost model
    label_encoders.pkl         — LabelEncoder dict keyed by column name
    feature_columns.json       — Ordered list of feature column names

Env vars:
    ENERGYGUARD_DATA_DIR    — path to data/ folder (default: ../../data)
    SUPABASE_URL            — used to backfill fraud_score in plant_registry after training
    SUPABASE_SERVICE_KEY    — required for backfill writes
"""

import os, sys, json, pickle, math
import pandas as pd
import numpy as np
from difflib import get_close_matches
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

# ── CSV paths ──────────────────────────────────────────────────────────────────
_script_dir = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.getenv(
    "ENERGYGUARD_DATA_DIR",
    os.path.join(_script_dir, "..", "..", "data"),
)
REGISTRY_CSV = os.path.join(CSV_DIR, "plant_master_registry.csv")
FRAUD_CSV    = os.path.join(CSV_DIR, "fraud_labels.csv")
MODEL_DIR    = os.path.dirname(os.path.abspath(__file__))  # backend/ml/

if not os.path.exists(REGISTRY_CSV):
    raise FileNotFoundError(
        f"Registry CSV not found at {os.path.abspath(REGISTRY_CSV)}\n"
        f"Set ENERGYGUARD_DATA_DIR or place CSVs in EnergyGuard/data/"
    )

print(f"\n{'='*60}\n  EnergyGuard XGBoost Training\n{'='*60}")
print(f"  Registry : {os.path.abspath(REGISTRY_CSV)}")
print(f"  Fraud CSV: {os.path.abspath(FRAUD_CSV)}\n")

# ── 1. Load CSVs ───────────────────────────────────────────────────────────────
plants = pd.read_csv(REGISTRY_CSV)
frauds = pd.read_csv(FRAUD_CSV)
print(f"  Loaded {len(plants)} plants, {len(frauds)} fraud cases")

# ── 2. Label matching — O(cases × log(plants)) ────────────────────────────────
# Avoids O(cases × plants) SequenceMatcher nested loop (would take 10-15 min)
plants["fraud"]         = 0
plants["sample_weight"] = 1.0

plant_names_lower = plants["plant_name"].fillna("").str.lower().tolist()
owner_names_lower = plants["owner"].fillna("").str.lower().tolist()

matched_count = 0
for _, case in frauds.iterrows():
    if case["confidence"] == "LOW":
        continue
    weight = 0.5 if case["confidence"] == "MEDIUM" else 1.0

    pn_matches = get_close_matches(
        str(case["plant_name"]).lower(), plant_names_lower, n=3, cutoff=0.70
    )
    cn_matches = get_close_matches(
        str(case["company_name"]).lower(), owner_names_lower, n=3, cutoff=0.70
    )
    idxs = {plant_names_lower.index(m) for m in pn_matches} | \
           {owner_names_lower.index(m) for m in cn_matches}
    for idx in idxs:
        plants.at[idx, "fraud"]         = 1
        plants.at[idx, "sample_weight"] = weight
        matched_count += 1

print(f"  Fraud labels matched to {matched_count} plant rows "
      f"({plants['fraud'].sum()} unique plants flagged)")

# ── 3. Feature engineering ────────────────────────────────────────────────────
le_dict: dict[str, LabelEncoder] = {}
for col in ["fuel_type", "state", "data_source", "location_accuracy"]:
    le = LabelEncoder()
    plants[col + "_enc"] = le.fit_transform(plants[col].fillna("unknown").astype(str))
    le_dict[col] = le

# Numeric features
plants["capacity_mw"]      = pd.to_numeric(plants["capacity_mw"],      errors="coerce")
plants["latitude"]         = pd.to_numeric(plants["latitude"],          errors="coerce")
plants["longitude"]        = pd.to_numeric(plants["longitude"],         errors="coerce")
plants["commissioning_year"] = pd.to_numeric(plants["commissioning_year"], errors="coerce")

plants["capacity_mw"].fillna(plants["capacity_mw"].median(), inplace=True)
plants["latitude"].fillna(plants["latitude"].median(), inplace=True)
plants["longitude"].fillna(plants["longitude"].median(), inplace=True)

plants["has_owner"]        = plants["owner"].notna().astype(int)
plants["has_wiki"]         = plants["wiki_url"].notna().astype(int) if "wiki_url" in plants.columns else 0
plants["age_years"]        = 2026 - plants["commissioning_year"].fillna(2020)
plants["is_large_plant"]   = (plants["capacity_mw"] > 100).astype(int)
plants["is_user_submitted"]= (plants.get("data_source", pd.Series(dtype=str)) == "user_submitted").astype(int)

FEATURE_COLS = [
    "fuel_type_enc", "state_enc", "data_source_enc", "location_accuracy_enc",
    "capacity_mw", "age_years", "latitude", "longitude",
    "has_owner", "has_wiki", "is_large_plant", "is_user_submitted",
]

X = plants[FEATURE_COLS].values.astype(float)
y = plants["fraud"].values
w = plants["sample_weight"].values

print(f"\n  Features  : {len(FEATURE_COLS)} columns")
print(f"  Positives : {y.sum()} fraud / {len(y)} total ({y.mean()*100:.1f}%)")

# ── 4. Train XGBoost ──────────────────────────────────────────────────────────
model = xgb.XGBClassifier(
    n_estimators=200,
    max_depth=4,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    eval_metric="logloss",
    scale_pos_weight=max(1, int((len(y) - y.sum()) / max(y.sum(), 1))),
    random_state=42,
    verbosity=0,
)

# 5-fold CV
print("\n  5-Fold Cross-Validation:")
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
for fold, (tr_idx, va_idx) in enumerate(skf.split(X, y), 1):
    model.fit(X[tr_idx], y[tr_idx], sample_weight=w[tr_idx])
    preds = model.predict(X[va_idx])
    proba = model.predict_proba(X[va_idx])[:, 1]
    p = precision_score(y[va_idx], preds, zero_division=0)
    r = recall_score(y[va_idx], preds, zero_division=0)
    f = f1_score(y[va_idx], preds, zero_division=0)
    try:
        auc = roc_auc_score(y[va_idx], proba)
    except Exception:
        auc = float("nan")
    print(f"    Fold {fold}: P={p:.3f}  R={r:.3f}  F1={f:.3f}  AUC={auc:.3f}")

# Final fit on all data
model.fit(X, y, sample_weight=w)
print("\n  Final model trained on full dataset.")

# ── 5. Save artifacts ─────────────────────────────────────────────────────────
model_path    = os.path.join(MODEL_DIR, "xgboost_fraud_model.json")
encoders_path = os.path.join(MODEL_DIR, "label_encoders.pkl")
features_path = os.path.join(MODEL_DIR, "feature_columns.json")

model.save_model(model_path)
with open(encoders_path, "wb") as f:
    pickle.dump(le_dict, f)
with open(features_path, "w") as f:
    json.dump(FEATURE_COLS, f)

print(f"\n  Saved: {model_path}")
print(f"  Saved: {encoders_path}")
print(f"  Saved: {features_path}")

# ── 6. Back-fill fraud_score in Supabase ──────────────────────────────────────
proba_all = model.predict_proba(X)[:, 1]
plants["fraud_score"] = proba_all

SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")

if SUPABASE_URL and SUPABASE_SERVICE_KEY:
    from supabase import create_client
    sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
    print(f"\n  Back-filling fraud_score for {len(plants)} plants in Supabase...")
    chunk_size = 500
    total_updated = 0
    for i in range(0, len(plants), chunk_size):
        chunk = plants.iloc[i : i + chunk_size][["plant_id", "plant_name", "fraud_score"]]
        records = [
            {
                "plant_id": row["plant_id"], 
                "plant_name": row["plant_name"],
                "fraud_score": round(float(row["fraud_score"]), 4)
            }
            for _, row in chunk.iterrows()
            if pd.notna(row["plant_id"])
        ]
        if records:
            sb.table("plant_registry").upsert(records, on_conflict="plant_id").execute()
            total_updated += len(records)
    print(f"  ✅  fraud_score updated for {total_updated} plants")
else:
    print("\n  ⚠️  SUPABASE_URL/SUPABASE_SERVICE_KEY not set — skipping Supabase backfill")
    print("     Run load_registry.py first, then re-run this script with Supabase env vars.")

print(f"\n{'='*60}")
print(f"  🎉  Training complete!")
print(f"      Model: xgboost_fraud_model.json")
print(f"      Top-5 features by importance:")
importances = model.feature_importances_
top5 = sorted(zip(FEATURE_COLS, importances), key=lambda x: -x[1])[:5]
for feat, imp in top5:
    print(f"        {feat:<30} {imp:.4f}")
print(f"{'='*60}\n")
