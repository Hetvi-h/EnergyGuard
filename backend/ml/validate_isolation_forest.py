"""
validate_isolation_forest.py — Independent Validation of Bagged Isolation Forest Ensemble.

Performs three independent validation checks:
1. Known Fraud Sensitivity: Score all 51 known fraud cases and compute fraction ranking in top 10% most anomalous.
2. Demographic False Positive Test (Veera Solar Farm EG_03015): Check whether Veera is flagged as anomalous or normal.
3. XGBoost False Positives Cross-Check: Sample 20 clean plants that XGBoost scored HIGH/CRITICAL and test their Isolation Forest anomaly score.
"""

import os
import sys
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
import pickle
import numpy as np
import pandas as pd

_ML_DIR = os.path.dirname(os.path.abspath(__file__))
_BACKEND_DIR = os.path.dirname(_ML_DIR)
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

from ml.features import engineer_plant_features, FEATURE_COLS
from ml.thresholds import get_risk_level
from ml.train_xgboost import VERIFIED_FRAUD_PLANT_MAP

REGISTRY_CSV = os.path.join(_BACKEND_DIR, "..", "data", "plant_master_registry.csv")
ENSEMBLE_PKL = os.path.join(_ML_DIR, "isolation_forest_ensemble.pkl")
XGB_JSON = os.path.join(_ML_DIR, "xgboost_fraud_model.json")


def load_ensemble():
    if not os.path.exists(ENSEMBLE_PKL):
        raise FileNotFoundError(f"Ensemble artifact not found at {ENSEMBLE_PKL}. Run train_isolation_forest first.")
    with open(ENSEMBLE_PKL, "rb") as f:
        return pickle.load(f)


def score_ensemble(X: np.ndarray, ensemble: dict) -> tuple[np.ndarray, np.ndarray]:
    """Score feature matrix X against the 12 bagged Isolation Forest models.
    Returns (raw_neg_scores, norm_scores).
    """
    models = ensemble["models"]
    min_score = ensemble["min_score"]
    max_score = ensemble["max_score"]
    
    raw_list = []
    for model in models:
        model.n_jobs = 1
        raw_list.append(-model.decision_function(X))
    avg_raw = np.mean(raw_list, axis=0)
    norm = np.clip((avg_raw - min_score) / (max_score - min_score), 0.0, 1.0)
    return avg_raw, norm


def validate():
    print(f"\n{'='*70}\n  EnergyGuard Bagged Isolation Forest Validation\n{'='*70}")
    
    ensemble = load_ensemble()
    plants = pd.read_csv(REGISTRY_CSV)
    plants_feat, feature_cols, le_dict = engineer_plant_features(plants, fit_encoders=True)
    X_all = plants_feat[feature_cols].values.astype(float)
    
    raw_all, norm_all = score_ensemble(X_all, ensemble)
    plants["iso_raw"] = raw_all
    plants["iso_norm"] = norm_all
    
    # 90th percentile threshold (Top 10% most anomalous)
    p90_raw = ensemble["p90_score"]
    p90_norm = float(np.percentile(norm_all, 90.0))
    
    # Also load XGBoost model for side-by-side comparison
    import xgboost as xgb
    xgb_model = xgb.XGBClassifier()
    if os.path.exists(XGB_JSON):
        xgb_model.load_model(XGB_JSON)
        plants["xgb_score"] = xgb_model.predict_proba(X_all)[:, 1]
    else:
        plants["xgb_score"] = plants.get("fraud_score", 0.0)

    # Mark known fraud cases vs clean
    fraud_ids = set(VERIFIED_FRAUD_PLANT_MAP.keys())
    plants["is_known_fraud"] = plants["plant_id"].isin(fraud_ids)
    
    # ── Test 1: Known Fraud Sensitivity ──────────────────────────────────────────
    fraud_df = plants[plants["is_known_fraud"]]
    top10_frauds = fraud_df[fraud_df["iso_raw"] >= p90_raw]
    fraction_top10 = len(top10_frauds) / len(fraud_df) if len(fraud_df) > 0 else 0
    
    print(f"\n[Test 1] Sensitivity on Known Fraud Cases ({len(fraud_df)} cases)")
    print(f"  Top 10% Anomaly Threshold (p90) : raw >= {p90_raw:.4f} (norm >= {p90_norm:.4f})")
    print(f"  Known frauds in Top 10%         : {len(top10_frauds)} / {len(fraud_df)} ({fraction_top10*100:.1f}%)")
    print(f"  Average anomaly score (fraud)   : {fraud_df['iso_norm'].mean():.4f} vs registry ({plants['iso_norm'].mean():.4f})")

    # ── Test 2: Demographic False Positive Test (Veera Solar Farm EG_03015) ──────
    veera = plants[plants["plant_id"] == "EG_03015"]
    print(f"\n[Test 2] Veera Solar Farm (EG_03015) Independent Check")
    if not veera.empty:
        v_row = veera.iloc[0]
        v_xgb = v_row["xgb_score"]
        v_iso_norm = v_row["iso_norm"]
        v_iso_raw = v_row["iso_raw"]
        v_xgb_risk = get_risk_level(v_xgb)
        v_iso_risk = get_risk_level(v_iso_norm)
        
        is_top10 = v_iso_raw >= p90_raw
        print(f"  Plant Name          : {v_row['plant_name']}")
        print(f"  XGBoost Fraud Score : {v_xgb:.4f} ({v_xgb_risk})")
        print(f"  Isolation Forest    : {v_iso_norm:.4f} ({v_iso_risk}) | Top 10% Anomalous? {'YES' if is_top10 else 'NO'}")
        if v_iso_risk in ["LOW", "MEDIUM"] and v_xgb_risk in ["HIGH", "CRITICAL"]:
            print("  [OK] RESULT: Signals DISAGREE in a useful way! Isolation Forest correctly recognizes")
            print("     Veera as normal/moderate demographic variation rather than a statistical outlier.")
        else:
            print("  [INFO] RESULT: Both models flag Veera as elevated.")
    else:
        print("  [WARN] Veera Solar Farm not found in registry.")

    # ── Test 3: XGBoost False Positives Cross-Check ──────────────────────────────
    clean_plants = plants[~plants["is_known_fraud"]]
    xgb_fps = clean_plants[clean_plants["xgb_score"] >= 0.55]
    print(f"\n[Test 3] XGBoost False Positives Cross-Check")
    print(f"  Clean plants flagged HIGH/CRITICAL by XGBoost (>= 0.55): {len(xgb_fps)} plants")
    
    if len(xgb_fps) > 0:
        n_sample = min(20, len(xgb_fps))
        sample_fps = xgb_fps.sample(n=n_sample, random_state=101)
        
        iso_high = sample_fps[sample_fps["iso_norm"] >= 0.55]
        iso_low = sample_fps[sample_fps["iso_norm"] < 0.55]
        
        print(f"  Out of {n_sample} random XGBoost false positives:")
        print(f"    * Also flagged HIGH/CRITICAL by Isolation Forest (>= 0.55) : {len(iso_high)} ({len(iso_high)/n_sample*100:.1f}%)")
        print(f"    * Scored LOW/MEDIUM by Isolation Forest (< 0.55)           : {len(iso_low)} ({len(iso_low)/n_sample*100:.1f}%)")
        
        print("\n  Sample breakdown (up to 10):")
        print(f"    {'Plant ID':<10} {'Plant Name':<30} {'XGB Score':<12} {'Iso Score':<12} {'Agreement'}")
        print("    " + "-"*75)
        for _, r in sample_fps.head(10).iterrows():
            agr = "AGREE (Anomalous)" if r["iso_norm"] >= 0.55 else "DISAGREE (Iso Normal)"
            pname = str(r['plant_name']).encode('ascii', 'replace').decode()[:28]
            print(f"    {r['plant_id']:<10} {pname:<30} {r['xgb_score']:<12.4f} {r['iso_norm']:<12.4f} {agr}")
    
    print(f"\n{'='*70}\n")


if __name__ == "__main__":
    validate()
