"""
fraud_scorer.py — Lazy-loaded inference module for XGBoost fraud scoring.

Usage:
    from ml.fraud_scorer import score_plant

    result = score_plant({
        "fuel_type": "Solar",
        "state": "Rajasthan",
        "data_source": "NPP",
        "location_accuracy": "exact",
        "capacity_mw": 500,
        "commissioning_year": 2020,
        "latitude": 27.5,
        "longitude": 71.9,
        "owner": "Adani Green Energy Ltd",
        "wiki_url": "https://en.wikipedia.org/...",
    })
    # → {"fraud_score": 0.72, "risk_level": "HIGH", "top_risk_factors": [...], "model_version": "xgb_v1"}
"""

import os, json, pickle, logging
import numpy as np
from ml.thresholds import get_risk_level
from ml.features import extract_inference_features

logger = logging.getLogger(__name__)

_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# Module-level singletons — loaded lazily on first call to score_plant()
_model    = None
_encoders = None
_features = None
_explainer = None
_stats    = None
_ensemble = None


def _load() -> None:
    global _model, _encoders, _features, _explainer, _stats, _ensemble
    import xgboost as xgb
    import shap

    model_path    = os.path.join(_MODEL_DIR, "xgboost_fraud_model.json")
    encoders_path = os.path.join(_MODEL_DIR, "label_encoders.pkl")
    features_path = os.path.join(_MODEL_DIR, "feature_columns.json")
    stats_path    = os.path.join(_MODEL_DIR, "training_stats.json")

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}. "
            f"Run `python ml/train_xgboost.py` from backend/ first."
        )

    _model = xgb.XGBClassifier()
    _model.load_model(model_path)
    with open(encoders_path, "rb") as f:
        _encoders = pickle.load(f)
    with open(features_path) as f:
        _features = json.load(f)
    if os.path.exists(stats_path):
        with open(stats_path) as f:
            _stats = json.load(f)
    else:
        _stats = {
            "capacity_mw_median": 10.0,
            "global_owner_rate": 0.26767,
            "peer_group_owner_rates": {}
        }
    _explainer = shap.TreeExplainer(_model)

    ensemble_path = os.path.join(_MODEL_DIR, "isolation_forest_ensemble.pkl")
    if os.path.exists(ensemble_path):
        try:
            with open(ensemble_path, "rb") as f:
                _ensemble = pickle.load(f)
            logger.info("Bagged Isolation Forest ensemble loaded.")
        except Exception as e:
            logger.warning(f"Failed to load Isolation Forest ensemble: {e}")
    else:
        logger.info("No Isolation Forest ensemble found at isolation_forest_ensemble.pkl.")

    logger.info("XGBoost fraud scorer loaded.")


def _build_feature_vector(plant: dict) -> np.ndarray:
    """Build the feature vector matching train_xgboost.py via shared extract_inference_features."""
    return extract_inference_features(plant, _encoders, _features, _stats)


_RISK_FACTOR_LABELS = {
    "fuel_type_enc":               "Unusual fuel type for this state",
    "state_enc":                   "State with elevated fraud case history",
    # location_accuracy_enc excluded: confirmed disguised label leak (Jul 2026)
    "capacity_mw":                 "Plant capacity is anomalously large or small for this category",
    "age_years":                   "Unusually young plant — recently commissioned",
    "owner_anomaly":               "No registered owner, despite peers in this state+technology typically having one",
    "has_wiki":                    "No independent Wikipedia entry to corroborate existence",
    "is_large_plant":              "Capacity exceeds 100 MW — large-scale claim warrants verification",
    "owner_rate_in_peer_group":    "Peer group (same state+fuel type) has low owner-registration rate",
    "capacity_near_eia_threshold": "Capacity in 20-24.99 MW band — just under 25 MW EIA/central-scrutiny threshold (project-splitting pattern)",
    "nearby_shared_owner_count":   "Multiple plants by the same owner exist within 2 km — shared-infrastructure splitting pattern",
}


def _get_shap_description(feat_name: str, feat_val: float, shap_val: float) -> str:
    """Returns human-readable explanation text that accurately matches the SHAP direction."""
    direction = "↑ increases risk" if shap_val > 0 else "↓ decreases risk"
    if feat_name == "has_wiki":
        if feat_val > 0 or shap_val <= 0:
            return f"Independent Wikipedia entry corroborates plant existence ({direction})"
        else:
            return f"No independent Wikipedia entry to corroborate existence ({direction})"
    elif feat_name == "owner_anomaly":
        if feat_val > 0 or shap_val > 0:
            return f"No registered owner, despite peers in this state+technology typically having one ({direction})"
        else:
            return f"Owner registration status is normal for peers in this category ({direction})"
    elif feat_name == "capacity_near_eia_threshold":
        if feat_val > 0 or shap_val > 0:
            return f"Capacity in 20-24.99 MW band — just under 25 MW EIA/central-scrutiny threshold (project-splitting pattern) ({direction})"
        else:
            return f"Capacity is outside the 20-24.99 MW EIA evasion band ({direction})"
    elif feat_name == "nearby_shared_owner_count":
        if feat_val > 0 or shap_val > 0:
            return f"Multiple plants by the same owner exist within 2 km — shared-infrastructure splitting pattern ({direction})"
        else:
            return f"No same-owner cluster detected within 2 km ({direction})"
    elif feat_name == "age_years":
        if shap_val > 0:
            return f"Unusually young plant — recently commissioned ({direction})"
        else:
            return f"Established plant age and commissioning timeline ({direction})"
    elif feat_name == "capacity_mw":
        if shap_val > 0:
            return f"Plant capacity is anomalously large or small for this category ({direction})"
        else:
            return f"Plant capacity is within typical range for this category ({direction})"
    elif feat_name == "is_large_plant":
        if feat_val > 0 or shap_val > 0:
            return f"Capacity exceeds 100 MW — large-scale claim warrants verification ({direction})"
        else:
            return f"Standard plant scale (<100 MW) ({direction})"
    elif feat_name == "state_enc":
        if shap_val > 0:
            return f"State with elevated fraud case history ({direction})"
        else:
            return f"State with standard baseline fraud profile ({direction})"
    elif feat_name == "fuel_type_enc":
        if shap_val > 0:
            return f"Unusual fuel type pattern for this state ({direction})"
        else:
            return f"Typical fuel type for this region ({direction})"
    elif feat_name == "owner_rate_in_peer_group":
        if shap_val > 0:
            return f"Peer group (same state+fuel type) has low owner-registration rate ({direction})"
        else:
            return f"Peer group registration rate is normal ({direction})"
    else:
        label = _RISK_FACTOR_LABELS.get(feat_name, feat_name)
        return f"{label} ({direction})"


def score_plant(plant: dict) -> dict:
    """
    Score a plant dict for fraud risk.

    Returns:
        {
            "fraud_score": float (0-1),
            "risk_level":  "LOW" | "MEDIUM" | "HIGH" | "CRITICAL",
            "top_risk_factors": list[str],  # top 3 SHAP contributors
            "model_version": "xgb_v1",
        }
    Raises FileNotFoundError if model hasn't been trained yet.
    """
    if _model is None:
        _load()

    X = _build_feature_vector(plant)
    fraud_score = float(_model.predict_proba(X)[0, 1])

    # Risk level thresholds via shared helper
    risk_level = get_risk_level(fraud_score)

    # SHAP values for explainability
    try:
        shap_vals = _explainer.shap_values(X)[0]  # shape: (n_features,)
        # Top 3 features by absolute SHAP contribution (positive = increases fraud risk)
        top_idxs = np.argsort(np.abs(shap_vals))[::-1][:3]
        top_risk_factors = []
        for idx in top_idxs:
            feat_name = _features[idx]
            feat_val = float(X[0, idx])
            shap_val = float(shap_vals[idx])
            top_risk_factors.append(_get_shap_description(feat_name, feat_val, shap_val))
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}")
        top_risk_factors = []

    # Anomaly scoring via Bagged Isolation Forest ensemble (stratified by fuel_type)
    anomaly_score = 0.0
    anomaly_risk_level = "LOW"
    if _ensemble is not None:
        try:
            fuel_type_str = str(plant.get("fuel_type", "Unknown")).strip()
            if not fuel_type_str or fuel_type_str == "nan":
                fuel_type_str = "Unknown"
            
            # Fallback to the largest stratum if unknown fuel_type not found
            if fuel_type_str not in _ensemble:
                fuel_type_str = list(_ensemble.keys())[0]
                
            ensemble = _ensemble[fuel_type_str]
            models = ensemble["models"]
            min_s = ensemble["min_score"]
            max_s = ensemble["max_score"]
            raw_list = []
            for model in models:
                model.n_jobs = 1
                raw_list.append(-model.decision_function(X))
            avg_raw = np.mean(raw_list, axis=0)[0]
            norm_s = float(np.clip((avg_raw - min_s) / (max_s - min_s), 0.0, 1.0))
            anomaly_score = round(norm_s, 4)
            anomaly_risk_level = get_risk_level(anomaly_score)
        except Exception as e:
            logger.warning(f"Anomaly scoring failed: {e}")
            anomaly_score = 0.0
            anomaly_risk_level = "UNKNOWN"

    # Compute legacy infrastructure flag for UI suppression
    try:
        cap_mw = float(plant.get("capacity_mw") or 0.0)
        comm_yr = float(plant.get("commissioning_year") or 0.0)
        has_wiki = bool(plant.get("wiki_url") and str(plant.get("wiki_url")).strip().lower() != "nan")
        has_owner = bool(plant.get("owner") and str(plant.get("owner")).strip().lower() != "nan")
        
        is_legacy = bool(cap_mw > 500 and (0 < comm_yr < 2010) and has_wiki and has_owner)
    except:
        is_legacy = False

    return {
        "fraud_score":         round(fraud_score, 4),
        "risk_level":          risk_level,
        "xgboost_fraud_score": round(fraud_score, 4),
        "xgboost_risk_level":  risk_level,
        "anomaly_score":       anomaly_score,
        "anomaly_risk_level":  anomaly_risk_level,
        "is_legacy_infrastructure": is_legacy,
        "top_risk_factors":    top_risk_factors,
        "model_version":       "xgb_v1+iso_strat_v1",
    }


def score_plants_batch(plants: list[dict]) -> list[dict]:
    """Fast vectorized batch scoring for a list of plant dicts in <0.2 seconds total."""
    if not plants:
        return []
    if _model is None:
        _load()

    X_list = [_build_feature_vector(p) for p in plants]
    X = np.vstack(X_list)
    xgb_scores = _model.predict_proba(X)[:, 1]

    anomaly_scores = np.zeros(len(plants))
    if _ensemble is not None:
        try:
            default_key = list(_ensemble.keys())[0] if _ensemble else None
            for idx, plant in enumerate(plants):
                fuel_type_str = str(plant.get("fuel_type", "Unknown")).strip()
                if not fuel_type_str or fuel_type_str == "nan" or fuel_type_str not in _ensemble:
                    fuel_type_str = default_key

                if fuel_type_str in _ensemble:
                    ensemble = _ensemble[fuel_type_str]
                    models = ensemble["models"]
                    min_s = ensemble["min_score"]
                    max_s = ensemble["max_score"]
                    x_single = X[idx:idx+1]
                    raw_vals = np.array([-m.decision_function(x_single)[0] for m in models])
                    avg_raw = float(np.mean(raw_vals))
                    anomaly_scores[idx] = round(float(np.clip((avg_raw - min_s) / (max_s - min_s), 0.0, 1.0)), 4)
        except Exception:
            pass

    # Pre-calculate vectorized isolation forest scores by group for extreme speed
    if _ensemble is not None:
        try:
            default_key = list(_ensemble.keys())[0]
            grouped_indices = {}
            for idx, plant in enumerate(plants):
                ft = str(plant.get("fuel_type", "Unknown")).strip()
                if not ft or ft == "nan" or ft not in _ensemble:
                    ft = default_key
                grouped_indices.setdefault(ft, []).append(idx)

            for ft, idxs in grouped_indices.items():
                if ft not in _ensemble or not idxs:
                    continue
                ensemble = _ensemble[ft]
                models = ensemble["models"]
                min_s = ensemble["min_score"]
                max_s = ensemble["max_score"]
                X_sub = X[idxs]
                raw_mat = np.column_stack([-m.decision_function(X_sub) for m in models])
                avg_raw = np.mean(raw_mat, axis=1)
                norm_s = np.clip((avg_raw - min_s) / (max_s - min_s), 0.0, 1.0)
                for k, orig_idx in enumerate(idxs):
                    anomaly_scores[orig_idx] = round(float(norm_s[k]), 4)
        except Exception:
            pass

    results = []
    for i, plant in enumerate(plants):
        xgb_score = float(xgb_scores[i])
        risk_level = get_risk_level(xgb_score)
        anomaly_score = float(anomaly_scores[i])

        try:
            cap_mw = float(plant.get("capacity_mw") or 0.0)
            comm_yr = float(plant.get("commissioning_year") or 0.0)
            has_wiki = bool(plant.get("wiki_url") and str(plant.get("wiki_url")).strip().lower() != "nan")
            has_owner = bool(plant.get("owner") and str(plant.get("owner")).strip().lower() != "nan")
            is_legacy = bool(cap_mw > 500 and (0 < comm_yr < 2010) and has_wiki and has_owner)
        except Exception:
            is_legacy = False

        results.append({
            "plant_id": plant.get("plant_id"),
            "xgboost_fraud_score": round(xgb_score, 4),
            "anomaly_score": anomaly_score,
            "is_legacy_infrastructure": is_legacy,
            "risk_level": risk_level,
        })
    return results

