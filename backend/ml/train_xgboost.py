#!/usr/bin/env python3
"""
train_xgboost.py — Train XGBoost fraud scoring model on the 4,584-plant registry.

========================================================================================
  MODEL CARD: EnergyGuard XGBoost Fraud Triage Model (xgb_v1 - July 2026)
========================================================================================
1. WHAT IT IS: A registry-metadata anomaly triage signal designed to rank power plants
   by metadata suspiciousness and prioritize investigation order. It is NOT a fraud
   verdict system or standalone evidence of legal guilt.

2. TRAINING DATA & LIMITATIONS: Trained on 4,584 Indian power plants with 51 positive
   verified fraud records across 50 physical clusters. Evaluated using GroupKFold(5)
   grouped by physical site coordinates to prevent sub-plot memorization. Known
   overrepresentation of Karnataka small-hydro projects (36/51 in training set).

3. KNOWN BLIND SPOT (INVISIBLE BILLING FRAUD): Only evaluates physical and administrative
   registry metadata (capacity, owner, age, fuel, state, wiki documentation). Cannot
   detect fraud committed purely at the financial, tariff, or billing layer on well-
   documented plants (e.g., Bhadla Avaada/Aditya Birla, Rewa Ultra Mega Solar). When
   evaluated on metadata alone without regional training memorization, these plants
   correctly score LOW/MEDIUM (0.01 to 0.30) because their physical records are clean.

4. MEASURED HOLDOUT PERFORMANCE (State Holdout at Threshold = 0.50, seed=42):
   All numbers from `python -m ml.model_diagnostics --action holdout --state <STATE>`.
   - Gujarat Holdout     : Precision 0.571 | Recall 1.000 | AUC 1.000 (Catches 4/4)
   - Maharashtra Holdout : Precision 1.000 | Recall 0.667 | AUC 0.777 (Catches 2/3)
   - Karnataka Holdout   : Precision 0.171 | Recall 0.867 | AUC 0.915 (Catches 13/15)
   - Rajasthan Holdout   : Precision 0.000 | Recall 0.000 | AUC 0.924 (Financial/tariff
                           cases get clean metadata scores when Rajasthan is held out)

5. THRESHOLD CALIBRATION & RECOMMENDED USAGE:
   fraud_scorer.py cutoffs: LOW < 0.30, MEDIUM 0.30-0.55, HIGH 0.55-0.75, CRITICAL >= 0.75.
   These are initial defaults, not formally calibrated. All 51 confirmed fraud score >= 0.60.
   Legit median = 0.0024. See MODEL_CARD.md for full percentile distribution.
========================================================================================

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
from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import GroupKFold
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
import xgboost as xgb
from dotenv import load_dotenv
from ml.features import engineer_plant_features, FEATURE_COLS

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

# ── 2. Label matching — manually verified plant_id map only ───────────────────
# Direct registry lookup (Jul 2026). No fuzzy matching. Owner-only hits excluded.
# See backend/ml/verify_near_exact.py for lookup audit trail.
VERIFIED_FRAUD_PLANT_MAP: dict[str, dict[str, str]] = {
    "EG_00716": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00717": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00718": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00723": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00738": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00739": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00740": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00741": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00742": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_00743": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_01418": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_01420": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_01421": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_01423": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_01424": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_01425": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_02582": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_03093": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_03094": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_03095": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_03096": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_03954": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04555": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04556": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04557": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04558": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04559": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04560": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04561": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04562": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04563": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04564": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04565": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04566": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04567": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04568": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04569": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04570": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04571": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04572": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04573": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04574": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04575": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04576": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04577": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04578": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04579": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04580": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04581": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04582": {"case_id": "verified_fraud", "confidence": "HIGH"},
    "EG_04584": {"case_id": "verified_fraud", "confidence": "HIGH"},
}

plants["fraud"]         = 0
plants["sample_weight"] = 1.0
plants["fraud_case_id"] = ""

applied = []
for plant_id, meta in VERIFIED_FRAUD_PLANT_MAP.items():
    mask = plants["plant_id"] == plant_id
    if not mask.any():
        print(f"  ⚠️  Verified plant_id {plant_id} not in registry — skipped")
        continue
    weight = 0.5 if meta["confidence"] == "MEDIUM" else 1.0
    plants.loc[mask, "fraud"]         = 1
    plants.loc[mask, "sample_weight"] = weight
    plants.loc[mask, "fraud_case_id"] = meta["case_id"]
    name = plants.loc[mask, "plant_name"].iloc[0]
    applied.append((plant_id, name, meta["case_id"], meta["confidence"]))

print(f"  Verified fraud map: {len(VERIFIED_FRAUD_PLANT_MAP)} entries, "
      f"{plants['fraud'].sum()} plants flagged")
for plant_id, name, case_id, conf in applied:
    print(f"    {plant_id} | {name} | {case_id} | {conf}")

# NOTE: data_source is intentionally excluded from LabelEncoding — it directly
# encodes our annotation method ('fraud_case_verified_addition') and would be
# a direct label leak, not a real signal.
#
# GOING-FORWARD RULE: any feature derived from a field we manually filled in when
# adding a verified fraud row (rather than a field that came from the original bulk
# scrape) is SUSPECT BY DEFAULT and must pass the check_location_accuracy_leakage()-
# style cross-tab test before being added to FEATURE_COLS.
# Use shared feature engineering module
plants, _, le_dict = engineer_plant_features(plants, fit_encoders=True)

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

# ── 4a. Build cluster_id grouping key ─────────────────────────────────────────
# Purpose: prevent sub-plots of the same physical park from leaking across
# train/test folds (Bhadla 10 sub-plots, Pavagada 6, Ananthapuramu 4, etc.).
#
# Strategy (two-pass):
#   Primary   — round lat/lon to 2 d.p. (~1 km grid cell) for plants with coords.
#   Fallback  — strip trailing parenthetical + digits from plant_name to get the
#               "park name stem"; group plants that share a stem in the same state.
#               e.g. "Bhadla (Avaada) Solar Park" → stem "Bhadla".

import re as _re

def _name_stem(name: str) -> str:
    """Return the name prefix before the first '(' or trailing number group."""
    if not isinstance(name, str):
        return "unknown"
    s = _re.split(r'[\(\[]|\s+\d', name)[0].strip().lower()
    return s if s else name.lower()


lat_s  = pd.to_numeric(plants["latitude"],  errors="coerce")
lon_s  = pd.to_numeric(plants["longitude"], errors="coerce")
has_coords = lat_s.notna() & lon_s.notna()

cluster_ids = []
for i, row in plants.iterrows():
    if has_coords[i]:
        lat_r = round(float(lat_s[i]), 2)
        lon_r = round(float(lon_s[i]), 2)
        cid = f"geo:{lat_r},{lon_r}"
    else:
        stem  = _name_stem(row.get("plant_name", ""))
        state = str(row.get("state", "unknown")).lower()[:12]
        cid = f"stem:{stem[:30]}|{state}"
    cluster_ids.append(cid)

plants["cluster_id"] = cluster_ids
cluster_id_arr = plants["cluster_id"].values

n_clusters       = plants["cluster_id"].nunique()
n_fraud_clusters = plants[plants["fraud"] == 1]["cluster_id"].nunique()
print(f"\n  Cluster grouping summary:")
print(f"    Total clusters (unique sites) : {n_clusters}")
print(f"    Clusters containing fraud     : {n_fraud_clusters}")
print(f"    Avg plants per cluster        : {len(plants)/n_clusters:.1f}")

# Spot-check: show the largest clusters to confirm park sub-plots are grouped
print("    Largest clusters (top 5 by size):")
top_clusters = plants.groupby("cluster_id").size().nlargest(5)
for cid, sz in top_clusters.items():
    sample_name = plants[plants["cluster_id"] == cid]["plant_name"].iloc[0]
    sample_name_clean = str(sample_name).encode('ascii', 'replace').decode()[:45]
    print(f"      {cid[:45]:<45}  n={sz:3d}  e.g. '{sample_name_clean}'")

# ── 4b. GroupKFold cross-validation ───────────────────────────────────────────
# GroupKFold does NOT guarantee class balance per fold (can't stratify AND group
# simultaneously). Folds with zero positive examples will show AUC=nan — that
# is expected and honest rather than being suppressed.
print("\n  5-Fold GroupKFold Cross-Validation (grouped by physical site cluster):")
print("  [No shuffle in GroupKFold — fold assignment is deterministic by group order]")
gkf = GroupKFold(n_splits=5)
fold_aucs = []
for fold, (tr_idx, va_idx) in enumerate(gkf.split(X, y, groups=cluster_id_arr), 1):
    n_pos_tr = y[tr_idx].sum()
    n_pos_va = y[va_idx].sum()
    model.fit(X[tr_idx], y[tr_idx], sample_weight=w[tr_idx])
    preds = model.predict(X[va_idx])
    proba = model.predict_proba(X[va_idx])[:, 1]
    p = precision_score(y[va_idx], preds, zero_division=0)
    r = recall_score(y[va_idx], preds, zero_division=0)
    f = f1_score(y[va_idx], preds, zero_division=0)
    try:
        auc = roc_auc_score(y[va_idx], proba)
        fold_aucs.append(auc)
    except Exception:
        auc = float("nan")  # fold has no positives — expected for grouped split
    print(f"    Fold {fold}: P={p:.3f}  R={r:.3f}  F1={f:.3f}  AUC={auc:.3f}  "
          f"[val: {len(va_idx)} plants, {n_pos_va} fraud / {n_pos_tr} fraud in train]")

if fold_aucs:
    print(f"\n  Mean AUC across scorable folds: {sum(fold_aucs)/len(fold_aucs):.3f} "
          f"(n={len(fold_aucs)} folds with positive val examples)")

# Final fit on all data
model.fit(X, y, sample_weight=w)
print("\n  Final model trained on full dataset.")

# ── 5. Save artifacts ─────────────────────────────────────────────────────────
model_path    = os.path.join(MODEL_DIR, "xgboost_fraud_model.json")
encoders_path = os.path.join(MODEL_DIR, "label_encoders.pkl")
features_path = os.path.join(MODEL_DIR, "feature_columns.json")
stats_path    = os.path.join(MODEL_DIR, "training_stats.json")

model.save_model(model_path)
with open(encoders_path, "wb") as f:
    pickle.dump(le_dict, f)
with open(features_path, "w") as f:
    json.dump(FEATURE_COLS, f)

# Save training statistics needed by fraud_scorer.py at inference time.
# This ensures the inference path uses the exact same peer-group owner rates
# and capacity median as training — no hardcoded approximations.
_peer_group_rates = (
    plants.groupby(["state", "fuel_type"], observed=True)["has_owner"]
    .mean()
    .to_dict()
)
# Convert tuple keys (state, fuel_type) to "state||fuel_type" for JSON serialization
peer_group_rates_json = {
    f"{state}||{fuel_type}": round(float(rate), 6)
    for (state, fuel_type), rate in _peer_group_rates.items()
}
training_stats = {
    "capacity_mw_median": round(float(plants["capacity_mw"].median()), 4),
    "global_owner_rate": round(float(plants["has_owner"].mean()), 6),
    "peer_group_owner_rates": peer_group_rates_json,
}
with open(stats_path, "w") as f:
    json.dump(training_stats, f, indent=2)

print(f"\n  Saved: {model_path}")
print(f"  Saved: {encoders_path}")
print(f"  Saved: {features_path}")
print(f"  Saved: {stats_path} ({len(peer_group_rates_json)} peer groups, median_cap={training_stats['capacity_mw_median']})")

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
    print(f"  fraud_score updated for {total_updated} plants")
else:
    print("\n  ⚠️  SUPABASE_URL/SUPABASE_SERVICE_KEY not set — skipping Supabase backfill")
    print("     Run load_registry.py first, then re-run this script with Supabase env vars.")

print(f"\n{'='*60}")
print(f"  Training complete!")
print(f"      Model: xgboost_fraud_model.json")
print(f"      Top-5 features by importance:")
importances = model.feature_importances_
top5 = sorted(zip(FEATURE_COLS, importances), key=lambda x: -x[1])[:5]
for feat, imp in top5:
    print(f"        {feat:<30} {imp:.4f}")
print(f"{'='*60}\n")
