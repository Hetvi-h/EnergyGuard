"""
features.py — Shared Feature Engineering & Extraction for XGBoost Fraud Model.

Single source of truth for:
  1. FEATURE_COLS list
  2. engineer_plant_features(df) -> DataFrame feature engineering for training & diagnostics
  3. extract_inference_features(plant, encoders, features, stats) -> numpy array for live API scoring
"""

from typing import Optional, Tuple, Dict, List, Any
import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

FEATURE_COLS = [
    "fuel_type_enc",
    "state_enc",
    "capacity_mw",
    "age_years",
    "owner_anomaly",
    "has_wiki",
    "is_large_plant",
    "owner_rate_in_peer_group",
    "capacity_near_eia_threshold",
    "nearby_shared_owner_count",
]


def engineer_plant_features(
    df: pd.DataFrame,
    fit_encoders: bool = True,
    le_dict: Optional[Dict[str, LabelEncoder]] = None,
) -> Tuple[pd.DataFrame, List[str], Dict[str, LabelEncoder]]:
    """
    Apply all feature engineering transformations to a plant DataFrame.
    Used consistently across train_xgboost.py and model_diagnostics.py.

    Args:
        df: Input DataFrame containing plant registry rows.
        fit_encoders: If True, fit new LabelEncoders for fuel_type and state.
                      If False, use provided `le_dict` to transform.
        le_dict: Existing dictionary of LabelEncoders (when fit_encoders=False).

    Returns:
        (transformed_df, feature_cols, le_dict)
    """
    df = df.copy()
    if le_dict is None:
        le_dict = {}

    for col in ["fuel_type", "state"]:
        col_series = df[col].fillna("unknown").astype(str)
        if fit_encoders:
            le = LabelEncoder()
            df[col + "_enc"] = le.fit_transform(col_series)
            le_dict[col] = le
        else:
            if col not in le_dict:
                raise ValueError(f"LabelEncoder for {col} missing in le_dict")
            le = le_dict[col]
            # Map unseen classes to 'unknown' (or first class if 'unknown' not present)
            known_classes = set(le.classes_)
            fallback_val = "unknown" if "unknown" in known_classes else le.classes_[0]
            mapped_series = col_series.apply(lambda x: x if x in known_classes else fallback_val)
            df[col + "_enc"] = le.transform(mapped_series)

    # location_accuracy is computed for reference/diagnostics but NOT added to FEATURE_COLS
    if "location_accuracy" in df.columns:
        df["location_accuracy_enc"] = LabelEncoder().fit_transform(
            df["location_accuracy"].fillna("unknown").astype(str)
        )

    # Numeric features
    for col in ["capacity_mw", "latitude", "longitude", "commissioning_year"]:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce")

    if "capacity_mw" in df.columns:
        df["capacity_mw"] = df["capacity_mw"].fillna(df["capacity_mw"].median())
    if "latitude" in df.columns:
        df["latitude"] = df["latitude"].fillna(df["latitude"].median())
    if "longitude" in df.columns:
        df["longitude"] = df["longitude"].fillna(df["longitude"].median())

    df["has_owner"] = df["owner"].notna().astype(int) if "owner" in df.columns else 0
    df["has_wiki"] = df["wiki_url"].notna().astype(int) if "wiki_url" in df.columns else 0
    df["age_years"] = 2026 - df["commissioning_year"].fillna(2020) if "commissioning_year" in df.columns else 6.0
    df["is_large_plant"] = (df["capacity_mw"] > 100).astype(int)

    # Peer-group owner rate
    if "state" in df.columns and "fuel_type" in df.columns:
        _peer_group = df.groupby(["state", "fuel_type"], observed=True)["has_owner"].transform("mean")
        df["owner_rate_in_peer_group"] = _peer_group.fillna(df["has_owner"].mean())
    else:
        df["owner_rate_in_peer_group"] = df["has_owner"].mean()

    # owner_anomaly = 1 if plant has no owner AND its peer group usually has one (>50%)
    df["owner_anomaly"] = ((df["has_owner"] == 0) & (df["owner_rate_in_peer_group"] > 0.5)).astype(int)

    # capacity_near_eia_threshold
    df["capacity_near_eia_threshold"] = (
        (df["capacity_mw"] >= 20.0) & (df["capacity_mw"] < 25.0)
    ).astype(int)

    # nearby_shared_owner_count (2 km radius, exact owner match)
    if "latitude" in df.columns and "longitude" in df.columns and "owner" in df.columns:
        _lat = df["latitude"].values
        _lon = df["longitude"].values
        _own = df["owner"].fillna("").values
        _has_c = (~pd.isna(df["latitude"])) & (~pd.isna(df["longitude"]))
        _LAT_DEG = 0.018   # ~2 km
        _LON_DEG = 0.022   # ~2 km

        _nearby_count = np.zeros(len(df), dtype=int)
        _valid_idx = np.where(_has_c & (_own != ""))[0]

        for i in _valid_idx:
            lat_i, lon_i, own_i = _lat[i], _lon[i], _own[i]
            bbox = (
                (np.abs(_lat - lat_i) < _LAT_DEG) &
                (np.abs(_lon - lon_i) < _LON_DEG) &
                (np.arange(len(df)) != i)
            )
            candidates = np.where(bbox)[0]
            for j in candidates:
                if _own[j] == own_i:
                    _nearby_count[i] += 1

        df["nearby_shared_owner_count"] = _nearby_count
    else:
        df["nearby_shared_owner_count"] = 0

    return df, FEATURE_COLS, le_dict


def _encode_cat(col: str, val: Any, encoders: Dict[str, LabelEncoder]) -> int:
    """Helper to encode a categorical value at inference time; unknown -> 0."""
    if col not in encoders:
        return 0
    le = encoders[col]
    val_str = str(val) if val else "unknown"
    if val_str in le.classes_:
        return int(le.transform([val_str])[0])
    return 0


def extract_inference_features(
    plant: Dict[str, Any],
    encoders: Dict[str, LabelEncoder],
    features: Optional[List[str]] = None,
    stats: Optional[Dict[str, Any]] = None,
) -> np.ndarray:
    """
    Extract exact 2D feature array matching FEATURE_COLS from a plant dict at inference time.
    Used by ml.fraud_scorer.score_plant().
    """
    if features is None:
        features = FEATURE_COLS

    val_cap = plant.get("capacity_mw")
    if val_cap is None or val_cap == "":
        capacity_mw = float(stats.get("capacity_mw_median", 10.0)) if stats else 10.0
    else:
        try:
            capacity_mw = float(val_cap)
        except (ValueError, TypeError):
            capacity_mw = float(stats.get("capacity_mw_median", 10.0)) if stats else 10.0

    year        = float(plant.get("commissioning_year") or 2020)
    age_years   = 2026 - year
    has_owner   = 1 if plant.get("owner") else 0

    state_str   = str(plant.get("state", "") or "")
    fuel_str    = str(plant.get("fuel_type", "") or "")
    peer_key    = f"{state_str}||{fuel_str}"

    if stats and "peer_group_owner_rates" in stats and peer_key in stats["peer_group_owner_rates"]:
        owner_rate_in_peer_group = float(stats["peer_group_owner_rates"][peer_key])
    elif stats and "global_owner_rate" in stats:
        owner_rate_in_peer_group = float(stats["global_owner_rate"])
    else:
        owner_rate_in_peer_group = 1.0 if has_owner else 0.5

    owner_anomaly = 1 if (has_owner == 0 and owner_rate_in_peer_group > 0.5) else 0

    vec = {
        "fuel_type_enc":              _encode_cat("fuel_type",         plant.get("fuel_type", ""), encoders),
        "state_enc":                  _encode_cat("state",             plant.get("state", ""), encoders),
        "capacity_mw":                capacity_mw,
        "age_years":                  age_years,
        "owner_anomaly":              owner_anomaly,
        "has_wiki":                   1 if plant.get("wiki_url") else 0,
        "is_large_plant":             1 if capacity_mw > 100 else 0,
        "owner_rate_in_peer_group":   owner_rate_in_peer_group,
        "capacity_near_eia_threshold": 1 if 20.0 <= capacity_mw < 25.0 else 0,
        "nearby_shared_owner_count":  int(plant.get("nearby_shared_owner_count", 0) or 0),
    }
    return np.array([vec[f] for f in features], dtype=float).reshape(1, -1)
