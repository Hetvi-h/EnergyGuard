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

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/monitor", tags=["Monitor"])


@router.get("/stats")
async def get_monitor_stats():
    """High-level dashboard statistics."""
    sb = get_supabase()
    try:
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
        raise HTTPException(status_code=500, detail="Failed to fetch monitor stats")


@router.get("/high-risk")
async def get_high_risk_plants(limit: int = Query(default=50, ge=1, le=200)):
    """Return top N plants ordered by fraud_score descending."""
    sb = get_supabase()
    try:
        res = sb.table("plant_registry").select(
            "plant_id,plant_name,state,fuel_type,owner,capacity_mw,"
            "commissioning_year,fraud_score,location_accuracy,data_source"
        ).not_.is_("fraud_score", "null").order(
            "fraud_score", desc=True
        ).limit(limit).execute()

        plants = res.data or []

        # Annotate risk_level
        for p in plants:
            score = p.get("fraud_score") or 0
            if score >= 0.75:
                p["risk_level"] = "CRITICAL"
            elif score >= 0.55:
                p["risk_level"] = "HIGH"
            elif score >= 0.30:
                p["risk_level"] = "MEDIUM"
            else:
                p["risk_level"] = "LOW"

        return {"plants": plants, "total": len(plants)}
    except Exception as e:
        logger.error(f"High-risk query error: {e}")
        raise HTTPException(status_code=500, detail="Failed to fetch high-risk plants")


@router.get("/alerts")
async def get_plant_alerts(limit: int = Query(default=20, ge=1, le=100)):
    """Return recent unresolved plant alerts with plant info."""
    sb = get_supabase()
    try:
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
        raise HTTPException(status_code=500, detail="Failed to fetch alerts")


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
