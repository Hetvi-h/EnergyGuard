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

logger = logging.getLogger(__name__)

_MODEL_DIR = os.path.dirname(os.path.abspath(__file__))

# Module-level singletons — loaded lazily on first call to score_plant()
_model    = None
_encoders = None
_features = None
_explainer = None


def _load() -> None:
    global _model, _encoders, _features, _explainer
    import xgboost as xgb
    import shap

    model_path    = os.path.join(_MODEL_DIR, "xgboost_fraud_model.json")
    encoders_path = os.path.join(_MODEL_DIR, "label_encoders.pkl")
    features_path = os.path.join(_MODEL_DIR, "feature_columns.json")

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
    _explainer = shap.TreeExplainer(_model)
    logger.info("XGBoost fraud scorer loaded.")


def _encode_cat(col: str, val: str) -> int:
    """Encode a categorical value using the saved LabelEncoder; unknown → 0."""
    if col not in _encoders:
        return 0
    le = _encoders[col]
    val_str = str(val) if val else "unknown"
    if val_str in le.classes_:
        return int(le.transform([val_str])[0])
    return 0  # unseen label maps to 0 (same as "unknown")


def _build_feature_vector(plant: dict) -> np.ndarray:
    """Build the 12-element feature vector matching train_xgboost.py."""
    capacity_mw = float(plant.get("capacity_mw") or 50.0)
    lat         = float(plant.get("latitude")  or 20.0)
    lon         = float(plant.get("longitude") or 78.0)
    year        = float(plant.get("commissioning_year") or 2020)
    age_years   = 2026 - year

    vec = {
        "fuel_type_enc":         _encode_cat("fuel_type",         plant.get("fuel_type", "")),
        "state_enc":             _encode_cat("state",             plant.get("state", "")),
        "data_source_enc":       _encode_cat("data_source",       plant.get("data_source", "")),
        "location_accuracy_enc": _encode_cat("location_accuracy", plant.get("location_accuracy", "")),
        "capacity_mw":           capacity_mw,
        "age_years":             age_years,
        "latitude":              lat,
        "longitude":             lon,
        "has_owner":             1 if plant.get("owner") else 0,
        "has_wiki":              1 if plant.get("wiki_url") else 0,
        "is_large_plant":        1 if capacity_mw > 100 else 0,
        "is_user_submitted":     1 if plant.get("data_source") == "user_submitted" else 0,
    }
    return np.array([vec[f] for f in _features], dtype=float).reshape(1, -1)


_RISK_FACTOR_LABELS = {
    "fuel_type_enc":         "Unusual fuel type",
    "state_enc":             "High-risk state",
    "data_source_enc":       "Unverified data source",
    "location_accuracy_enc": "Approximate GPS coordinates",
    "capacity_mw":           "Large plant capacity",
    "age_years":             "Newly commissioned plant",
    "latitude":              "Remote location (latitude)",
    "longitude":             "Remote location (longitude)",
    "has_owner":             "No registered owner",
    "has_wiki":              "No Wikipedia entry",
    "is_large_plant":        "Capacity > 100 MW",
    "is_user_submitted":     "User-submitted (unverified)",
}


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

    # Risk level thresholds
    if fraud_score < 0.30:
        risk_level = "LOW"
    elif fraud_score < 0.55:
        risk_level = "MEDIUM"
    elif fraud_score < 0.75:
        risk_level = "HIGH"
    else:
        risk_level = "CRITICAL"

    # SHAP values for explainability
    try:
        shap_vals = _explainer.shap_values(X)[0]  # shape: (n_features,)
        # Top 3 features by absolute SHAP contribution (positive = increases fraud risk)
        top_idxs = np.argsort(np.abs(shap_vals))[::-1][:3]
        top_risk_factors = []
        for idx in top_idxs:
            feat_name = _features[idx]
            label = _RISK_FACTOR_LABELS.get(feat_name, feat_name)
            direction = "↑ increases" if shap_vals[idx] > 0 else "↓ decreases"
            top_risk_factors.append(f"{label} ({direction} risk)")
    except Exception as e:
        logger.warning(f"SHAP computation failed: {e}")
        top_risk_factors = []

    return {
        "fraud_score":       round(fraud_score, 4),
        "risk_level":        risk_level,
        "top_risk_factors":  top_risk_factors,
        "model_version":     "xgb_v1",
    }
