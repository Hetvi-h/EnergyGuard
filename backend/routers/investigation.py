"""
investigation.py — FastAPI router for shared investigation data layer across all 6 forensic layers.
Supports layer upserting, fetching by plant_id, deletion on plant switch, and dossier aggregation.
"""

import logging
from datetime import datetime, timezone
from typing import Optional, Any, Dict, List
from fastapi import APIRouter, HTTPException, Path
from pydantic import BaseModel, Field, field_validator
from db.supabase_client import get_supabase

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/api/investigation", tags=["Investigation Foundation"])

VALID_LAYERS = {"pmax", "xgboost", "lstm", "vlm", "graph", "nlp"}
VALID_VERDICTS = {
    "FRAUD", "CLEAR", "CLEAN", "SUSPICIOUS",
    "LOW", "MEDIUM", "HIGH", "CRITICAL",
    "INCONCLUSIVE", "PASS", "FAIL", "UNKNOWN"
}


class SaveLayerResultRequest(BaseModel):
    verdict: Optional[str] = Field(None, description="Verdict or risk tier from check")
    fraud_score: Optional[float] = Field(None, ge=0.0, le=1.0, description="Normalized fraud score between 0.0 and 1.0")
    input_payload: Optional[Any] = None
    output_payload: Optional[Any] = None
    weather_source: Optional[str] = None

    @field_validator("verdict")
    @classmethod
    def validate_verdict(cls, v: Optional[str]) -> Optional[str]:
        if v is None:
            return None
        v_clean = v.strip().upper()
        if v_clean not in VALID_VERDICTS:
            raise ValueError(f"Verdict '{v}' not allowed. Must be one of: {', '.join(sorted(VALID_VERDICTS))}")
        return v_clean


@router.post("/{plant_id}/{layer}")
async def save_investigation_layer(
    plant_id: str = Path(..., description="ID of the plant being investigated"),
    layer: str = Path(..., description="Layer name: pmax, xgboost, lstm, vlm, graph, nlp"),
    req: SaveLayerResultRequest = ...,
):
    """
    Upserts a check result for (plant_id, layer). Overwrites existing run if already present.
    """
    clean_layer = layer.lower().strip()
    if clean_layer not in VALID_LAYERS:
        raise HTTPException(
            status_code=400,
            detail=f"Invalid layer '{clean_layer}'. Must be one of: {', '.join(sorted(VALID_LAYERS))}",
        )

    row_data = {
        "plant_id": plant_id,
        "layer": clean_layer,
        "verdict": req.verdict,
        "fraud_score": req.fraud_score,
        "input_payload": req.input_payload,
        "output_payload": req.output_payload,
        "weather_source": req.weather_source,
        "updated_at": datetime.now(timezone.utc).isoformat(),
    }

    try:
        sb = get_supabase()
        res = (
            sb.table("investigation_results")
            .upsert(row_data, on_conflict="plant_id,layer")
            .execute()
        )
        saved = res.data[0] if res.data and len(res.data) > 0 else row_data
        return saved
    except Exception as exc:
        logger.error(f"Error upserting investigation layer {clean_layer} for plant {plant_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Failed to save investigation result: {exc}")


@router.get("/{plant_id}/dossier")
async def get_plant_dossier(plant_id: str = Path(...)):
    """
    Returns aggregated dossier data for a plant: plant metadata joined with status of all 6 layers.
    Note: defined before /{plant_id} so /dossier does not get swallowed by {plant_id}.
    """
    try:
        sb = get_supabase()
        # Fetch plant metadata
        plant_res = sb.table("plant_registry").select("*").eq("plant_id", plant_id).limit(1).execute()
        plant_meta = plant_res.data[0] if plant_res.data and len(plant_res.data) > 0 else {
            "plant_id": plant_id,
            "plant_name": f"Unknown Plant ({plant_id})",
            "capacity_mw": None,
            "state": None,
        }

        # Fetch investigation results
        inv_res = sb.table("investigation_results").select("*").eq("plant_id", plant_id).execute()
        rows = inv_res.data or []

        results_map = {
            "pmax": None,
            "xgboost": None,
            "lstm": None,
            "vlm": None,
            "graph": None,
            "nlp": None,
        }

        layers_completed = 0
        for row in rows:
            l = row.get("layer")
            if l in results_map:
                results_map[l] = {
                    "verdict": row.get("verdict"),
                    "fraud_score": row.get("fraud_score"),
                    "input_payload": row.get("input_payload"),
                    "output_payload": row.get("output_payload"),
                    "weather_source": row.get("weather_source"),
                    "created_at": row.get("created_at"),
                    "updated_at": row.get("updated_at"),
                }
                layers_completed += 1

        # Compute overall verdict (worst-case across all completed layers)
        VERDICT_SEVERITY = {
            "FRAUD": 5, "CRITICAL": 5, "HIGH": 4, "SUSPICIOUS": 3,
            "MEDIUM": 3, "LOW": 2, "INCONCLUSIVE": 1, "UNKNOWN": 1,
            "CLEAR": 0, "CLEAN": 0, "PASS": 0,
        }
        worst_severity = -1
        worst_verdict = "INSUFFICIENT_DATA"
        fraud_layers, clean_layers, suspicious_layers = [], [], []
        for layer_name, layer_data in results_map.items():
            if layer_data is None:
                continue
            v = (layer_data.get("verdict") or "").upper()
            sev = VERDICT_SEVERITY.get(v, -1)
            if sev > worst_severity:
                worst_severity = sev
                worst_verdict = v if v else "INSUFFICIENT_DATA"
            if sev >= 4:
                fraud_layers.append(layer_name.upper())
            elif sev >= 3:
                suspicious_layers.append(layer_name.upper())
            elif sev >= 0:
                clean_layers.append(layer_name.upper())

        # Build narrative summary
        plant_name = plant_meta.get("plant_name", plant_id)
        if layers_completed == 0:
            summary = f"No forensic layers have been evaluated for {plant_name}. Run the individual checks to compile a complete evidentiary record."
        elif worst_severity >= 4:
            summary = (
                f"CONFIRMED FRAUD INDICATORS detected for {plant_name} across {len(fraud_layers)} forensic layer(s): "
                f"{', '.join(fraud_layers)}. Evidence warrants immediate regulatory referral and audit escalation. "
                f"{layers_completed} of {len(VALID_LAYERS)} forensic checks completed."
            )
        elif worst_severity >= 3:
            summary = (
                f"SUSPICIOUS profile detected for {plant_name}. Anomalous signals found in {len(suspicious_layers)} layer(s): "
                f"{', '.join(suspicious_layers)}. Further investigation recommended before grant disbursement. "
                f"{layers_completed} of {len(VALID_LAYERS)} forensic checks completed."
            )
        else:
            summary = (
                f"No material fraud indicators detected for {plant_name}. "
                f"All {len(clean_layers)} evaluated forensic layer(s) returned clean or low-risk verdicts. "
                f"{layers_completed} of {len(VALID_LAYERS)} forensic checks completed."
            )

        return {
            "plant": plant_meta,
            "layers_completed": layers_completed,
            "layers_total": len(VALID_LAYERS),
            "results": results_map,
            "overall_verdict": worst_verdict,
            "summary": summary,
        }
    except Exception as exc:
        logger.error(f"Error compiling dossier for plant {plant_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Failed to compile dossier: {exc}")


@router.get("/{plant_id}")
async def get_plant_investigations(plant_id: str = Path(...)):
    """
    Returns ALL saved investigation rows for that plant_id across all layers.
    Returns empty list if none exist.
    """
    try:
        sb = get_supabase()
        res = sb.table("investigation_results").select("*").eq("plant_id", plant_id).execute()
        return res.data or []
    except Exception as exc:
        logger.error(f"Error fetching investigations for plant {plant_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Failed to fetch investigation results: {exc}")


@router.delete("/{plant_id}")
async def delete_plant_investigations(plant_id: str = Path(...)):
    """
    Deletes ALL rows for that plant_id across all layers when switching plants.
    Returns count of deleted rows.
    """
    try:
        sb = get_supabase()
        res = sb.table("investigation_results").delete().eq("plant_id", plant_id).execute()
        deleted_count = len(res.data) if res.data else 0
        logger.info(f"Deleted {deleted_count} investigation records for plant {plant_id}")
        return {"deleted_count": deleted_count, "plant_id": plant_id}
    except Exception as exc:
        logger.error(f"Error deleting investigations for plant {plant_id}: {exc}")
        raise HTTPException(status_code=500, detail=f"Failed to delete investigation records: {exc}")
