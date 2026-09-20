"""
model_diagnostics.py — Consolidated Diagnostic & Audit Suite for XGBoost Fraud Model

Provides reusable diagnostic functions that can be run anytime the model is retrained:
  1. test_random_legit_plants(): Verifies the model does not trigger false-positive alarms on clean/ordinary plants.
  2. test_group_holdout(state): Checks generalization across geographic clusters to ensure no hidden memorization shortcuts.
  3. check_shap_explanation(plant_ids): Audits SHAP drivers on specific plants for human defensibility.
  4. prove_no_leakage(): Verifies absence of label/coordinate leakage in features and model behavior.

Usage from terminal:
    python -m ml.model_diagnostics --action all
    python -m ml.model_diagnostics --action leakage
    python -m ml.model_diagnostics --action holdout --state Karnataka
    python -m ml.model_diagnostics --action shap --plant-ids EG_00716 EG_04572
"""

import os
import sys
import json
import pickle
import argparse
from collections import Counter
from typing import Optional, List, Dict, Any

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, precision_score, recall_score, f1_score

# Ensure backend root is in sys.path when running as script or module
_BACKEND_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _BACKEND_DIR not in sys.path:
    sys.path.insert(0, _BACKEND_DIR)

# Lazy import inside functions or top-level if needed
from ml.fraud_scorer import score_plant, _load as load_scorer
from ml.features import engineer_plant_features

# ── Paths & Constants ──────────────────────────────────────────────────────────
_ML_DIR = os.path.dirname(os.path.abspath(__file__))
_DATA_DIR = os.getenv("ENERGYGUARD_DATA_DIR", os.path.join(_BACKEND_DIR, "..", "data"))
REGISTRY_CSV = os.path.join(_DATA_DIR, "plant_master_registry.csv")
FRAUD_CSV = os.path.join(_DATA_DIR, "fraud_labels.csv")
FEATURES_JSON = os.path.join(_ML_DIR, "feature_columns.json")

# Verified fraud IDs matching train_xgboost.py VERIFIED_FRAUD_PLANT_MAP
VERIFIED_FRAUD_IDS = {
    "EG_00716", "EG_00717", "EG_00718", "EG_00723", "EG_00738", "EG_00739", "EG_00740",
    "EG_00741", "EG_00742", "EG_00743", "EG_01418", "EG_01420", "EG_01421", "EG_01423",
    "EG_01424", "EG_01425", "EG_02582", "EG_03093", "EG_03094", "EG_03095", "EG_03096",
    "EG_03954", "EG_04555", "EG_04556", "EG_04557", "EG_04558", "EG_04559", "EG_04560",
    "EG_04561", "EG_04562", "EG_04563", "EG_04564", "EG_04565", "EG_04566", "EG_04567",
    "EG_04568", "EG_04569", "EG_04570", "EG_04571", "EG_04572", "EG_04573", "EG_04574",
    "EG_04575", "EG_04576", "EG_04577", "EG_04578", "EG_04579", "EG_04580", "EG_04581",
    "EG_04582", "EG_04584",
}

ORIGINAL_LEGIT_SOURCES = {"GEM_Solar", "GEM_Wind", "WRI", "NPP", "Wiki-Solar", "GEM_Hydro"}


def _build_training_features(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """Helper calling shared engineer_plant_features for diagnostic holdout tests."""
    df_out, feature_cols, _ = engineer_plant_features(df, fit_encoders=True)
    return df_out, feature_cols


def test_random_legit_plants(
    n: int = 10,
    random_state: int = 99,
    check_with_owner: bool = False
) -> dict[str, Any]:
    """
    Tests `n` random legitimate plants from original registry sources to verify the model
    does not explode with false positives (e.g. simply detecting blank metadata).

    Args:
        n: Number of random legitimate plants to sample.
        random_state: Random seed for reproducibility.
        check_with_owner: If False, checks plants with BLANK owner. If True, checks plants WITH owner.
    """
    if not os.path.exists(REGISTRY_CSV):
        raise FileNotFoundError(f"Registry CSV not found at {REGISTRY_CSV}")

    df = pd.read_csv(REGISTRY_CSV)
    df["fraud"] = df["plant_id"].isin(VERIFIED_FRAUD_IDS).astype(int)

    owner_mask = df["owner"].notna() if check_with_owner else df["owner"].isna()
    legit = df[
        (df["fraud"] == 0) &
        df["data_source"].isin(ORIGINAL_LEGIT_SOURCES) &
        owner_mask
    ]

    sample_size = min(n, len(legit))
    sample = legit.sample(n=sample_size, random_state=random_state)

    owner_str = "WITH OWNER" if check_with_owner else "BLANK OWNER"
    print(f"\n==========================================================================")
    print(f"  TESTING {sample_size} RANDOM LEGITIMATE PLANTS ({owner_str})")
    print(f"==========================================================================")
    print(f"ID           Plant Name                             Source       Cap(MW)  Score   Level")
    print(f"------------------------------------------------------------------------------------------")

    results = []
    level_counts = Counter()

    for _, row in sample.iterrows():
        plant_dict = row.to_dict()
        res = score_plant(plant_dict)
        name = str(row.get("plant_name", "")).encode("ascii", "replace").decode()[:38]
        source = str(row.get("data_source", ""))[:12]
        cap = row.get("capacity_mw", 0)
        score = res["fraud_score"]
        level = res["risk_level"]
        level_counts[level] += 1
        results.append({"plant_id": row["plant_id"], "score": score, "level": level})
        print(f"{row['plant_id']:<12} {name:<38} {source:<12} {cap:>7}  {score:>6.4f}  {level}")

    print(f"------------------------------------------------------------------------------------------")
    print(f"Summary Risk Levels: {dict(level_counts)}")
    
    high_crit = level_counts["HIGH"] + level_counts["CRITICAL"]
    high_crit_rate = high_crit / max(sample_size, 1)
    if high_crit_rate > 0.3:
        print(f"[WARNING] High/Critical false-positive rate is {high_crit_rate*100:.1f}%.")
    else:
        print(f"[PASS] Model stays calm on ordinary legitimate plants (High/Crit rate: {high_crit_rate*100:.1f}%).")

    return {"sample_size": sample_size, "level_counts": dict(level_counts), "results": results}


def test_group_holdout(state: str = "Karnataka") -> dict[str, Any]:
    """
    Holds out an entire state/region during training and evaluates ONLY on that held-out group.
    Verifies whether state_enc or geographic clustering acts as a hidden memorization shortcut.

    Args:
        state: State name to hold out from training and evaluate on.
    """
    import xgboost as xgb

    if not os.path.exists(REGISTRY_CSV):
        raise FileNotFoundError(f"Registry CSV not found at {REGISTRY_CSV}")

    df = pd.read_csv(REGISTRY_CSV)
    df["fraud"] = df["plant_id"].isin(VERIFIED_FRAUD_IDS).astype(int)
    df, feature_cols = _build_training_features(df)

    train = df[df["state"] != state].copy()
    test = df[df["state"] == state].copy()

    X_tr = train[feature_cols].values.astype(float)
    y_tr = train["fraud"].values
    w_tr = np.ones(len(train), dtype=float)

    X_te = test[feature_cols].values.astype(float)
    y_te = test["fraud"].values

    print(f"\n==========================================================================")
    print(f"  HOLDOUT TEST: EVALUATING GENERALIZATION ON '{state.upper()}'")
    print(f"==========================================================================")
    print(f"Train set : {len(train)} plants ({y_tr.sum()} fraud)")
    print(f"Test set  : {len(test)} plants ({y_te.sum()} fraud)")

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=4, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, eval_metric="logloss",
        scale_pos_weight=max(1, int((len(y_tr) - y_tr.sum()) / max(y_tr.sum(), 1))),
        random_state=42, verbosity=0,
    )
    model.fit(X_tr, y_tr, sample_weight=w_tr)

    proba = model.predict_proba(X_te)[:, 1]
    preds = model.predict(X_te)

    def risk_level(s: float) -> str:
        if s < 0.30: return "LOW"
        elif s < 0.55: return "MEDIUM"
        elif s < 0.75: return "HIGH"
        else: return "CRITICAL"

    print(f"\n--- {state} Holdout True Fraud & High-Scoring Cases ---")
    print(f"{'ID':<12} {'Plant Name':<40} {'Actual':>7} {'Score':>8} {'Level'}")
    print("-" * 77)

    for i, (_, row) in enumerate(test.iterrows()):
        if y_te[i] == 1 or proba[i] > 0.40:
            name = str(row.get("plant_name", "")).encode("ascii", "replace").decode()[:38]
            actual = "FRAUD" if y_te[i] == 1 else "clean"
            print(f"{row['plant_id']:<12} {name:<40} {actual:>7} {proba[i]:>8.4f} {risk_level(proba[i])}")

    metrics = {}
    try:
        auc = roc_auc_score(y_te, proba)
        p = precision_score(y_te, preds, zero_division=0)
        r = recall_score(y_te, preds, zero_division=0)
        f = f1_score(y_te, preds, zero_division=0)
        metrics = {"auc": round(auc, 4), "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4)}
        print(f"\n{state} Holdout Metrics : P={p:.3f}  R={r:.3f}  F1={f:.3f}  AUC={auc:.3f}")
    except Exception as e:
        print(f"\nMetrics error: {e}")

    print("\n--- Diagnostic Interpretation ---")
    print("AUC > 0.80 : Features generalize across regions without pure coordinate memorization.")
    print("Precision  : Indicates false-positive rate on ordinary plants within the held-out state.")
    return metrics


def check_shap_explanation(
    plant_ids: Optional[list[str]] = None,
    inject: Optional[dict[str, Any]] = None
) -> dict[str, dict[str, Any]]:
    """
    Scores specific plants and prints human-readable SHAP explanations and risk factors.

    Args:
        plant_ids: List of plant IDs to explain. Defaults to key diagnostic cases.
        inject: Optional dictionary of attributes to override in the plant data before scoring.
    """
    if not os.path.exists(REGISTRY_CSV):
        raise FileNotFoundError(f"Registry CSV not found at {REGISTRY_CSV}")

    if plant_ids is None:
        plant_ids = [
            "EG_04572",  # Kagneri Mini Hydel (EIA splitting pattern)
            "EG_04565",  # Atria/Ganalu (EIA splitting pattern)
            "EG_00716",  # Bhadla Avaada (shared owner cluster)
            "EG_00717",  # Bhadla Aditya Birla (clean metadata, tariff fraud)
            "EG_00001",  # Hanur solar farm (clean baseline)
        ]

    df = pd.read_csv(REGISTRY_CSV)
    results = {}

    print(f"\n==========================================================================")
    print(f"  SHAP EXPLANATION AUDIT ({len(plant_ids)} plants)")
    print(f"==========================================================================")

    for pid in plant_ids:
        row = df[df["plant_id"] == pid]
        if row.empty:
            print(f"\n[WARNING] Plant ID '{pid}' not found in registry.")
            continue

        plant_dict = row.iloc[0].to_dict()
        if inject:
            plant_dict.update(inject)

        res = score_plant(plant_dict)
        results[pid] = res

        name = str(plant_dict.get("plant_name", "")).encode("ascii", "replace").decode()[:45]
        cap = plant_dict.get("capacity_mw", "?")
        eia = 1 if (isinstance(cap, (int, float)) and 20.0 <= float(cap) < 25.0) else 0

        print(f"\n  {pid} | {name}")
        print(f"  State={plant_dict.get('state')} | Fuel={plant_dict.get('fuel_type')} | Cap={cap} MW | EIA_flag={eia}")
        print(f"  Owner={str(plant_dict.get('owner') or 'NONE')[:55]}")
        print(f"  Loc_acc={plant_dict.get('location_accuracy')} | Wiki={'yes' if plant_dict.get('wiki_url') else 'no'}")
        if inject:
            print(f"  [Injected overrides: {inject}]")
        print(f"  -> Score: {res['fraud_score']} | Risk Level: {res['risk_level']}")
        print(f"  -> Top SHAP Drivers:")
        for i, factor in enumerate(res["top_risk_factors"], 1):
            clean_factor = factor.encode("ascii", "replace").decode()
            print(f"       {i}. {clean_factor}")

    return results


def check_location_accuracy_leakage() -> dict[str, Any]:
    """
    Tests whether location_accuracy_enc is a disguised label leak (analogous to data_source_enc).
    1. Cross-tabulates location_accuracy value against data_source across all plants.
    2. Cross-tabulates location_accuracy value directly against fraud label.
    3. Calculates overlap/leakage metrics to see if 'unknown'/'approximate' is just an artifact
       of manual entry for verified fraud cases.
    """
    if not os.path.exists(REGISTRY_CSV):
        raise FileNotFoundError(f"Registry CSV not found at {REGISTRY_CSV}")

    df = pd.read_csv(REGISTRY_CSV)
    df["fraud"] = df["plant_id"].isin(VERIFIED_FRAUD_IDS).astype(int)
    df["loc_acc"] = df["location_accuracy"].fillna("unknown").astype(str)

    print(f"\n==========================================================================")
    print(f"  LOCATION ACCURACY LEAKAGE AUDIT")
    print(f"==========================================================================")

    # 1. Cross-tab location_accuracy against data_source
    ct_source = pd.crosstab(df["data_source"].fillna("unknown"), df["loc_acc"], margins=True)
    print(f"\n--- 1. Cross-tabulation: data_source vs location_accuracy ---")
    print(ct_source.to_string())

    # Specifically check the fraud additions vs original sources
    fc_rows = df[df["data_source"] == "fraud_case_verified_addition"]
    print(f"\n--- Detail on 'fraud_case_verified_addition' (n={len(fc_rows)}) ---")
    print(fc_rows["loc_acc"].value_counts(dropna=False).to_string())

    # 2. Cross-tab location_accuracy directly against fraud label
    ct_fraud = pd.crosstab(df["loc_acc"], df["fraud"], margins=True)
    print(f"\n--- 2. Cross-tabulation: location_accuracy vs fraud label ---")
    print(ct_fraud.to_string())

    # Percentage breakdown across fraud=1 vs fraud=0
    fraud_1 = df[df["fraud"] == 1]
    fraud_0 = df[df["fraud"] == 0]
    f1_dist = fraud_1["loc_acc"].value_counts(normalize=True) * 100
    f0_dist = fraud_0["loc_acc"].value_counts(normalize=True) * 100

    print(f"\n--- Percentage Breakdown ---")
    print(f"{'location_accuracy':<20} {'% of fraud=1 (n='+str(len(fraud_1))+')':<26} {'% of fraud=0 (n='+str(len(fraud_0))+')':<26}")
    print("-" * 72)
    all_acc_vals = sorted(df["loc_acc"].unique())
    for val in all_acc_vals:
        p1 = f1_dist.get(val, 0.0)
        p0 = f0_dist.get(val, 0.0)
        print(f"{val:<20} {p1:>12.1f}%              {p0:>12.1f}%")

    # 3. Overlap / Leakage Summary
    unknown_approx_fraud = fraud_1[fraud_1["loc_acc"].isin(["unknown", "approximate"])].shape[0]
    unknown_approx_pct_fraud = (unknown_approx_fraud / max(len(fraud_1), 1)) * 100
    unknown_approx_pct_legit = (fraud_0[fraud_0["loc_acc"].isin(["unknown", "approximate"])].shape[0] / max(len(fraud_0), 1)) * 100

    print(f"\n--- 3. Overlap & Leakage Assessment ---")
    print(f"  {unknown_approx_pct_fraud:.1f}% of fraud labels have location_accuracy in ['unknown', 'approximate']")
    print(f"  versus {unknown_approx_pct_legit:.1f}% of legitimate (fraud=0) plants.")
    
    if unknown_approx_pct_fraud > 70 and unknown_approx_pct_legit < 40:
        print(f"\n[DIAGNOSTIC VERDICT]: HIGH RISK OF LABEL LEAK / ARTIFACT")
        print(f"  'unknown'/'approximate' location_accuracy heavily concentrates in manually added")
        print(f"  fraud cases, acting as a partial proxy for our annotation method.")
    else:
        print(f"\n[DIAGNOSTIC VERDICT]: MODERATE/MIXED SIGNAL")
        print(f"  While 'unknown'/'approximate' differs between groups, it is also shared across")
        print(f"  a substantial fraction ({unknown_approx_pct_legit:.1f}%) of legitimate plants.")

    return {
        "ct_source": ct_source.to_dict(),
        "ct_fraud": ct_fraud.to_dict(),
        "f1_dist": f1_dist.to_dict(),
        "f0_dist": f0_dist.to_dict(),
    }


def prove_no_leakage() -> bool:
    """
    Executes formal checks to prove absence of label leakage and coordinate memorization:
      1. Verifies no leaky columns ('data_source_enc', 'is_user_submitted', 'latitude', 'longitude', 'location_accuracy_enc') exist in model features.
      2. Verifies random legitimate plants do not trigger high/critical false-positive alerts.
    """
    print(f"\n==========================================================================")
    print(f"  LEAKAGE & MEMORIZATION AUDIT")
    print(f"==========================================================================")

    passed_all = True

    # 1. Feature Check
    if not os.path.exists(FEATURES_JSON):
        print(f"[FAIL] feature_columns.json not found at {FEATURES_JSON}")
        return False

    with open(FEATURES_JSON, "r") as f:
        features = json.load(f)

    forbidden = {"data_source_enc", "is_user_submitted", "latitude", "longitude", "location_accuracy_enc"}
    found_leaks = forbidden.intersection(set(features))

    if found_leaks:
        print(f"[FAIL] Leaky/memorization features found in active model: {found_leaks}")
        passed_all = False
    else:
        print(f"[PASS] Active model features are free of forbidden columns: {forbidden}")
        print(f"       Active features ({len(features)}): {features}")

    # 2. Random Legit Behavior Audit (Blank Owner)
    res_blank = test_random_legit_plants(n=10, random_state=101, check_with_owner=False)
    blank_hc_rate = (res_blank["level_counts"].get("HIGH", 0) + res_blank["level_counts"].get("CRITICAL", 0)) / max(res_blank["sample_size"], 1)
    if blank_hc_rate > 0.30:
        print(f"[FAIL] High/Critical rate on random blank-owner legit plants ({blank_hc_rate*100:.1f}%) exceeds 30% tolerance.")
        passed_all = False
    else:
        print(f"[PASS] Blank-owner legit plants well behaved ({blank_hc_rate*100:.1f}% High/Crit).")

    # 3. Random Legit Behavior Audit (With Owner)
    res_owner = test_random_legit_plants(n=10, random_state=101, check_with_owner=True)
    owner_hc_rate = (res_owner["level_counts"].get("HIGH", 0) + res_owner["level_counts"].get("CRITICAL", 0)) / max(res_owner["sample_size"], 1)
    if owner_hc_rate > 0.30:
        print(f"[FAIL] High/Critical rate on random with-owner legit plants ({owner_hc_rate*100:.1f}%) exceeds 30% tolerance.")
        passed_all = False
    else:
        print(f"[PASS] With-owner legit plants well behaved ({owner_hc_rate*100:.1f}% High/Crit).")

    print(f"\n==========================================================================")
    if passed_all:
        print(f"[PASS] COMPLETE AUDIT RESULT: ALL LEAKAGE CHECKS PASSED")
    else:
        print(f"[FAIL] COMPLETE AUDIT RESULT: LEAKAGE/GENERALIZATION WARNINGS DETECTED")
    print(f"==========================================================================")
    return passed_all


def main():
    parser = argparse.ArgumentParser(description="EnergyGuard XGBoost Model Diagnostic & Audit Suite")
    parser.add_argument(
        "--action", "-a",
        choices=["all", "random_legit", "holdout", "shap", "leakage", "loc_acc"],
        default="all",
        help="Diagnostic action to run (default: all)"
    )
    parser.add_argument(
        "--state", "-s",
        default="Karnataka",
        help="State name to evaluate during holdout test (default: Karnataka)"
    )
    parser.add_argument(
        "--plant-ids", "-p",
        nargs="+",
        help="Specific plant IDs to explain with SHAP"
    )
    args = parser.parse_args()

    if args.action in ("all", "loc_acc"):
        check_location_accuracy_leakage()

    if args.action in ("all", "leakage"):
        prove_no_leakage()

    if args.action in ("all", "random_legit"):
        test_random_legit_plants(n=10, random_state=42, check_with_owner=False)
        test_random_legit_plants(n=10, random_state=42, check_with_owner=True)

    if args.action in ("all", "holdout"):
        test_group_holdout(state=args.state)

    if args.action in ("all", "shap"):
        check_shap_explanation(plant_ids=args.plant_ids)


if __name__ == "__main__":
    main()
