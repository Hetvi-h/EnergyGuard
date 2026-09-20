"""
monitor.py — EnergyGuard monitoring endpoints.

Endpoints:
    GET /api/monitor/stats         — total plants, high-risk count, active alerts, new this week
    GET /api/monitor/high-risk     — top N plants by fraud_score DESC
    GET /api/monitor/alerts        — recent unresolved plant_alerts
"""

from fastapi import APIRouter, HTTPException, Query
import logging
from db.supabase_client import get_supabase
from datetime import datetime, timedelta, timezone
from ml.thresholds import get_risk_level

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/monitor", tags=["Monitor"])


@router.get("/stats")
async def get_monitor_stats():
    """High-level dashboard statistics."""
    try:
        sb = get_supabase()
        # Total plants
        total_res = sb.table("plant_registry").select("plant_id", count="exact").execute()
        total_plants = total_res.count or 0

        # High-risk plants (fraud_score >= 0.55)
        high_risk_res = sb.table("plant_registry").select(
            "plant_id", count="exact"
        ).gte("fraud_score", 0.55).execute()
        high_risk_count = high_risk_res.count or 0

        # Active (unresolved) alerts
        alerts_res = sb.table("plant_alerts").select(
            "id", count="exact"
        ).eq("resolved", False).execute()
        active_alerts = alerts_res.count or 0

        # Plants discovered this week (data_source = NPP_autodiscovery, last 7 days)
        week_ago = (datetime.now(timezone.utc) - timedelta(days=7)).isoformat()
        new_res = sb.table("plant_registry").select(
            "plant_id", count="exact"
        ).eq("data_source", "NPP_autodiscovery").gte("last_updated", week_ago).execute()
        discovered_this_week = new_res.count or 0

        return {
            "total_plants":        total_plants,
            "high_risk_count":     high_risk_count,
            "active_alerts":       active_alerts,
            "discovered_this_week": discovered_this_week,
        }
    except Exception as e:
        logger.error(f"Monitor stats error: {e}")
        return {
            "total_plants": 0,
            "high_risk_count": 0,
            "active_alerts": 0,
            "discovered_this_week": 0,
        }


@router.get("/high-risk")
async def get_high_risk_plants(limit: int = Query(default=50, ge=1, le=200)):
    """Return top N plants ordered by fraud_score descending."""
    try:
        sb = get_supabase()
        res = sb.table("plant_registry").select(
            "plant_id,plant_name,state,fuel_type,owner,capacity_mw,"
            "commissioning_year,fraud_score,location_accuracy,data_source"
        ).not_.is_("fraud_score", "null").order(
            "fraud_score", desc=True
        ).limit(limit).execute()

        plants = res.data or []

        # Annotate risk_level via shared helper
        for p in plants:
            p["risk_level"] = get_risk_level(p.get("fraud_score"))

        return {"plants": plants, "total": len(plants)}
    except Exception as e:
        logger.error(f"High-risk query error: {e}")
        return {"plants": [], "total": 0}


@router.get("/alerts")
async def get_plant_alerts(limit: int = Query(default=20, ge=1, le=100)):
    """Return recent unresolved plant alerts with plant info."""
    try:
        sb = get_supabase()
        res = sb.table("plant_alerts").select(
            "id,plant_id,alert_type,alert_data,severity,created_at"
        ).eq("resolved", False).order(
            "created_at", desc=True
        ).limit(limit).execute()

        alerts = res.data or []

        # Enrich with plant names
        plant_ids = list({a["plant_id"] for a in alerts if a.get("plant_id")})
        plant_map: dict = {}
        if plant_ids:
            plants_res = sb.table("plant_registry").select(
                "plant_id,plant_name,state,owner"
            ).in_("plant_id", plant_ids).execute()
            plant_map = {p["plant_id"]: p for p in (plants_res.data or [])}

        for alert in alerts:
            pid = alert.get("plant_id")
            alert["plant"] = plant_map.get(pid, {})

        return {"alerts": alerts, "total": len(alerts)}
    except Exception as e:
        logger.error(f"Alerts query error: {e}")
        return {"alerts": [], "total": 0}


@router.patch("/alerts/{alert_id}/resolve")
async def resolve_alert(alert_id: int):
    """Mark an alert as resolved."""
    import os
    from supabase import create_client
    url = os.getenv("SUPABASE_URL")
    key = os.getenv("SUPABASE_SERVICE_KEY")
    if not url or not key:
        raise HTTPException(status_code=500, detail="SUPABASE_SERVICE_KEY not configured")
    try:
        create_client(url, key).table("plant_alerts").update(
            {"resolved": True}
        ).eq("id", alert_id).execute()
        return {"message": f"Alert {alert_id} resolved"}
    except Exception as e:
        logger.error(f"Resolve alert error: {e}")
        raise HTTPException(status_code=500, detail="Failed to resolve alert")


@router.get("/state-fraud")
async def get_state_fraud():
    """
    Returns per-state fraud aggregates for the heatmap visualization.

    Strategy:
    1. Fetch all plant_registry rows with state + fraud_score (seeded from XGBoost).
    2. Fetch the latest investigation_results rows (layer=xgboost) to overlay
       live-computed fraud_score where available, falling back to registry score.
    3. Group by state: return count, mean_score, max_score, high_risk_count (score>=0.55).
    """
    try:
        sb = get_supabase()

        # 1. Registry baseline: plant_id → (state, fraud_score)
        reg_res = sb.table("plant_registry").select(
            "plant_id,state,fraud_score"
        ).not_.is_("state", "null").execute()
        registry_rows = reg_res.data or []

        plant_scores: dict[str, dict] = {}
        for r in registry_rows:
            pid = r["plant_id"]
            plant_scores[pid] = {
                "state": r["state"],
                "score": r.get("fraud_score") or 0.0,
            }

        # 2. Override with live investigation scores where available
        inv_res = sb.table("investigation_results").select(
            "plant_id,fraud_score"
        ).eq("layer", "xgboost").not_.is_("fraud_score", "null").execute()
        for r in (inv_res.data or []):
            pid = r["plant_id"]
            if pid in plant_scores and r.get("fraud_score") is not None:
                plant_scores[pid]["score"] = float(r["fraud_score"])

        # 3. Aggregate by state
        from collections import defaultdict
        state_buckets: dict[str, list[float]] = defaultdict(list)
        for info in plant_scores.values():
            state = info["state"]
            if state:
                state_buckets[state].append(info["score"])

        HIGH_RISK_THRESHOLD = 0.55
        results = []
        for state, scores in sorted(state_buckets.items()):
            mean_score = sum(scores) / len(scores)
            results.append({
                "state": state,
                "plant_count": len(scores),
                "mean_fraud_score": round(mean_score, 4),
                "max_fraud_score": round(max(scores), 4),
                "high_risk_count": sum(1 for s in scores if s >= HIGH_RISK_THRESHOLD),
            })

        # Sort by mean_fraud_score descending for chart ordering
        results.sort(key=lambda x: x["mean_fraud_score"], reverse=True)
        return {"states": results, "total_states": len(results)}

    except Exception as e:
        logger.error(f"State fraud query error: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to compute state fraud data: {e}")

