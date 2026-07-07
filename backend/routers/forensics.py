from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
import httpx
import logging
import difflib
from uuid import uuid4
from typing import Optional
from datetime import datetime, timedelta, timezone
from services.news_service import get_supabase, nlp

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/forensics", tags=["Forensics"])

class PmaxRequest(BaseModel):
    company_name: str
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    date: str = Field(..., description="YYYYMMDD format")
    claimed_kwh: float = Field(..., gt=0)
    capacity_mw: float = Field(..., gt=0)
    panel_type: str = Field(default="standard", description="mono | poly | thin_film | standard")
    panel_efficiency: float | None = Field(default=None, ge=0.10, le=0.30, description="Override panel efficiency (0.10-0.30)")
    temp_coefficient: float | None = Field(default=None, ge=0.001, le=0.006, description="Override temp coefficient (0.001-0.006)")

class PmaxResponse(BaseModel):
    p_max_kwh: float
    fraud_ratio: float
    verdict: str
    irradiance: float
    temperature: float
    nasa_data_date: str
    explanation: str
    # Date adjustment metadata
    date_adjusted: bool
    original_date: str
    adjusted_date: str
    # Physics parameters used
    panel_efficiency: float
    temp_coefficient: float
    panel_type: str

@router.post("/pmax", response_model=PmaxResponse)
async def calculate_pmax(req: PmaxRequest):
    # ── Date lag fix: NASA POWER has a 2-3 day processing lag ─────────────────
    today = datetime.now(timezone.utc).date()
    try:
        req_date = datetime.strptime(req.date, "%Y%m%d").date()
    except ValueError:
        raise HTTPException(status_code=400, detail="Date must be in YYYYMMDD format (e.g. 20240115)")

    date_adjusted = False
    original_date = req.date
    if (today - req_date).days < 3:
        req_date = today - timedelta(days=3)
        date_adjusted = True
    adjusted_date_str = req_date.strftime("%Y%m%d")

    # ── Panel type presets ─────────────────────────────────────────────────────
    # User-supplied overrides take precedence; panel_type sets the defaults.
    if req.panel_type == "mono":
        eta = req.panel_efficiency if req.panel_efficiency is not None else 0.20
        beta = req.temp_coefficient if req.temp_coefficient is not None else 0.004
    elif req.panel_type == "poly":
        eta = req.panel_efficiency if req.panel_efficiency is not None else 0.17
        beta = req.temp_coefficient if req.temp_coefficient is not None else 0.0045
    elif req.panel_type == "thin_film":
        eta = req.panel_efficiency if req.panel_efficiency is not None else 0.13
        beta = req.temp_coefficient if req.temp_coefficient is not None else 0.002
    else:  # "standard" or unrecognised
        eta = req.panel_efficiency if req.panel_efficiency is not None else 0.18
        beta = req.temp_coefficient if req.temp_coefficient is not None else 0.004

    # ── NASA POWER API ─────────────────────────────────────────────────────────
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M",
        "community": "RE",
        "longitude": req.longitude,
        "latitude": req.latitude,
        "start": adjusted_date_str,
        "end": adjusted_date_str,
        "format": "JSON"
    }

    async with httpx.AsyncClient(verify=False) as client:
        try:
            resp = await client.get(url, params=params, timeout=15.0)
            resp.raise_for_status()
            data = resp.json()
        except Exception as e:
            logger.error(f"NASA POWER API error: {e}")
            raise HTTPException(status_code=502, detail="Failed to fetch data from NASA POWER API")

    try:
        # Data format: properties.parameter.ALLSKY_SFC_SW_DWN.{YYYYMMDD}
        irradiance_dict = data["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
        temp_dict = data["properties"]["parameter"]["T2M"]

        i_val = irradiance_dict.get(adjusted_date_str)
        t_val = temp_dict.get(adjusted_date_str)

        if i_val is None or t_val is None or i_val == -999.0 or t_val == -999.0:
            raise HTTPException(
                status_code=400,
                detail=f"NASA data unavailable for date {adjusted_date_str}. Try an older date."
            )

        irradiance = float(i_val)
        temperature = float(t_val)
    except KeyError:
        raise HTTPException(status_code=500, detail="Unexpected response format from NASA POWER API")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error parsing NASA data: {e}")
        raise HTTPException(status_code=500, detail="Error processing NASA data")

    # ── P_max formula: P_max = C_kw × I × (1 - β × (Tc - Tref)) ─────────────
    # At STC (1000 W/m²), 1 kW of capacity generates 1 kWh per Peak Sun Hour (kWh/m²).
    # Effective collecting area (Area × η) is identically capacity_kw m².
    # Tc = T2M + 25  (cell temp ≈ ambient + 25°C under irradiance)
    capacity_kw = req.capacity_mw * 1000.0
    tc = temperature + 25
    tref = 25
    p_max_kwh = capacity_kw * irradiance * (1 - beta * (tc - tref))

    if p_max_kwh <= 0:
        fraud_ratio = 999.0  # Guard against zero/negative theoretical output
    else:
        fraud_ratio = req.claimed_kwh / p_max_kwh

    if fraud_ratio < 1.1:
        verdict = "CLEAR"
    elif fraud_ratio < 1.3:
        verdict = "SUSPICIOUS"
    else:
        verdict = "FRAUD"

    date_note = (
        f" (auto-adjusted from {original_date} — NASA POWER 3-day processing lag)"
        if date_adjusted else ""
    )
    explanation = (
        f"Based on NASA satellite data for {adjusted_date_str}{date_note}, "
        f"the location received {irradiance:.2f} kWh/m²/day of irradiance "
        f"at an average temperature of {temperature:.1f}°C. "
        f"Using {req.panel_type} panel parameters (η={eta:.2f}, β={beta:.4f}), "
        f"the theoretical maximum generation is {p_max_kwh:,.0f} kWh. "
        f"The claimed generation of {req.claimed_kwh:,.0f} kWh is "
        f"{(fraud_ratio * 100):.1f}% of the theoretical maximum."
    )

    return PmaxResponse(
        p_max_kwh=p_max_kwh,
        fraud_ratio=fraud_ratio,
        verdict=verdict,
        irradiance=irradiance,
        temperature=temperature,
        nasa_data_date=adjusted_date_str,
        explanation=explanation,
        date_adjusted=date_adjusted,
        original_date=original_date,
        adjusted_date=adjusted_date_str,
        panel_efficiency=eta,
        temp_coefficient=beta,
        panel_type=req.panel_type,
    )

@router.get("/companies")
async def search_companies(q: str = Query(..., min_length=2)):
    """Search for companies dynamically from stored news articles using spaCy."""
    sb = get_supabase()
    try:
        # Search title and description for the query
        res = sb.table("news_articles").select("title,description").or_(f"title.ilike.%{q}%,description.ilike.%{q}%").limit(50).execute()
        articles = res.data or []
        
        if not articles:
            return {"companies": []}
            
        companies = set()
        
        # Use spaCy to extract organizations
        if nlp is not None:
            for article in articles:
                text = f"{article.get('title', '')}. {article.get('description', '')}"
                # Limit text length for speed
                doc = nlp(text[:1000])
                for ent in doc.ents:
                    if ent.label_ == "ORG" and q.lower() in ent.text.lower():
                        # Clean up the name a bit
                        name = ent.text.strip().replace("\n", " ")
                        if len(name) > 2:
                            companies.add(name)
        
        # If spaCy didn't find ORGs but we matched ilike, just return the query as a suggestion if we want,
        # but the prompt said "based on company names mentioned". So if spaCy found it, return it.
        # If spaCy isn't loaded or found nothing, we might just return empty, and frontend falls back to free text.
        
        return {"companies": sorted(list(companies))}
    except Exception as e:
        logger.error(f"Error searching companies: {e}")
        return {"companies": []}


# ─────────────────────────────────────────────────────────────────────────────
# Plant Registry endpoints (Step 2)
# ─────────────────────────────────────────────────────────────────────────────

# Lazy-loaded in-memory cache of plant records (plant_id, plant_name, owner, …)
_plant_cache: list[dict] = []
_plant_cache_loaded: bool = False


def _load_plant_cache() -> None:
    """Load the registry into memory on first search. ~500 KB for 4,554 plants."""
    global _plant_cache, _plant_cache_loaded
    if _plant_cache_loaded:
        return
    try:
        sb = get_supabase()
        res = sb.table("plant_registry").select(
            "plant_id,plant_name,owner,state,fuel_type,capacity_mw,latitude,longitude,"
            "commissioning_year,status,location_accuracy,fraud_score"
        ).limit(6000).execute()
        _plant_cache = res.data or []
        _plant_cache_loaded = True
        logger.info(f"Plant cache loaded: {len(_plant_cache)} records")
    except Exception as e:
        logger.error(f"Failed to load plant cache: {e}")
        _plant_cache = []


class NewPlantRequest(BaseModel):
    plant_name: str
    fuel_type: str
    capacity_mw: float = Field(..., gt=0)
    latitude: float = Field(..., ge=-90, le=90)
    longitude: float = Field(..., ge=-180, le=180)
    state: str
    district: Optional[str] = None
    city: Optional[str] = None
    owner: Optional[str] = None
    operator: Optional[str] = None
    commissioning_year: Optional[int] = Field(default=None, ge=1990, le=2035)
    status: Optional[str] = None
    location_accuracy: Optional[str] = None


@router.get("/plant")
async def search_plant_registry(q: str = Query(..., min_length=2)):
    """Fuzzy-search the plant registry by plant name or owner."""
    _load_plant_cache()
    if not _plant_cache:
        return {"plants": [], "total": 0,
                "message": "Registry not loaded — run scripts/load_registry.py first"}

    query_lower = q.lower().strip()
    plant_names_lower = [p.get("plant_name", "").lower() for p in _plant_cache]
    owner_names_lower = [(p.get("owner") or "").lower() for p in _plant_cache]

    # Fuzzy match plant names
    pn_hits = difflib.get_close_matches(query_lower, plant_names_lower, n=6, cutoff=0.55)
    pn_idxs = {plant_names_lower.index(m) for m in pn_hits}

    # Fuzzy match owners (skip blanks)
    owner_pairs = [(i, o) for i, o in enumerate(owner_names_lower) if o]
    if owner_pairs:
        owner_strings = [o for _, o in owner_pairs]
        cn_hits = difflib.get_close_matches(query_lower, owner_strings, n=4, cutoff=0.6)
        cn_idxs = {owner_pairs[owner_strings.index(m)][0] for m in cn_hits}
    else:
        cn_idxs = set()

    matched = pn_idxs | cn_idxs

    # Substring fallback
    if not matched:
        for i, name in enumerate(plant_names_lower):
            if query_lower in name:
                matched.add(i)
                if len(matched) >= 10:
                    break

    results = []
    for idx in list(matched)[:8]:
        plant = _plant_cache[idx]
        ratio = difflib.SequenceMatcher(
            None, query_lower, plant.get("plant_name", "").lower()
        ).ratio()
        results.append({**plant, "exact_match": ratio > 0.9, "match_score": round(ratio, 3)})

    results.sort(key=lambda x: (-x["exact_match"], -x["match_score"]))
    return {"plants": results, "total": len(results)}


@router.get("/plant/{plant_id}")
async def get_plant_by_id(plant_id: str):
    """Return a full plant record plus fuzzy-matched fraud cases."""
    sb = get_supabase()
    try:
        res = sb.table("plant_registry").select("*").eq("plant_id", plant_id).limit(1).execute()
        rows = res.data or []
        if not rows:
            raise HTTPException(status_code=404, detail=f"Plant {plant_id} not found")
        plant = rows[0]
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error fetching plant {plant_id}: {e}")
        raise HTTPException(status_code=500, detail="Error fetching plant")

    # Fuzzy-match fraud cases by owner and plant name
    fraud_cases: list[dict] = []
    try:
        cases_res = sb.table("fraud_cases").select("*").limit(200).execute()
        all_cases = cases_res.data or []
        pname_lower = (plant.get("plant_name") or "").lower()
        owner_lower = (plant.get("owner") or "").lower()
        for case in all_cases:
            cn_r = difflib.SequenceMatcher(
                None, (case.get("company_name") or "").lower(), owner_lower
            ).ratio() if owner_lower else 0
            pn_r = difflib.SequenceMatcher(
                None, (case.get("plant_name") or "").lower(), pname_lower
            ).ratio() if pname_lower else 0
            if cn_r > 0.72 or pn_r > 0.72:
                fraud_cases.append({**case, "match_score": round(max(cn_r, pn_r), 3)})
        fraud_cases.sort(key=lambda x: -x["match_score"])
    except Exception as e:
        logger.warning(f"Could not load fraud cases for {plant_id}: {e}")

    return {"plant": plant, "fraud_cases": fraud_cases, "fraud_case_count": len(fraud_cases)}


@router.post("/plant", status_code=201)
async def add_plant_to_registry(req: NewPlantRequest):
    """Submit a new plant to the registry (auto-generates EG_USR_XXXXXXXX id)."""
    import os as _os
    from supabase import create_client as _cc
    url = _os.getenv("SUPABASE_URL")
    key = _os.getenv("SUPABASE_SERVICE_KEY")
    if not url or not key:
        raise HTTPException(status_code=500, detail="SUPABASE_SERVICE_KEY not configured")

    plant_id = f"EG_USR_{uuid4().hex[:8].upper()}"
    record = {
        "plant_id": plant_id,
        "plant_name": req.plant_name,
        "fuel_type": req.fuel_type,
        "capacity_mw": req.capacity_mw,
        "latitude": req.latitude,
        "longitude": req.longitude,
        "state": req.state,
        "district": req.district,
        "city": req.city,
        "owner": req.owner,
        "operator": req.operator,
        "commissioning_year": req.commissioning_year,
        "status": req.status,
        "location_accuracy": req.location_accuracy or "approximate",
        "data_source": "user_submitted",
        "fraud_score": None,
    }
    try:
        _cc(url, key).table("plant_registry").insert(record).execute()
    except Exception as e:
        logger.error(f"Error inserting plant: {e}")
        raise HTTPException(status_code=500, detail=f"Failed to add plant: {e}")

    # Bust cache so next search includes the new plant
    global _plant_cache_loaded
    _plant_cache_loaded = False
    return {"plant_id": plant_id, "message": "Plant added to registry", "plant": record}


# ─────────────────────────────────────────────────────────────────────────────
# XGBoost scoring endpoint (Step 3)
# ─────────────────────────────────────────────────────────────────────────────

@router.post("/score")
async def score_plant_endpoint(plant: dict):
    """
    Run XGBoost fraud scoring on a plant dict.

    Accepts any plant record dict (plant_id, fuel_type, state, capacity_mw, etc.).
    Returns fraud_score (0-1), risk_level, and top 3 SHAP-explained risk factors.
    Model must have been trained first: run `python ml/train_xgboost.py`.
    """
    try:
        from ml.fraud_scorer import score_plant
        result = score_plant(plant)
        return result
    except FileNotFoundError as e:
        raise HTTPException(
            status_code=503,
            detail=f"ML model not trained yet. {e}",
        )
    except Exception as e:
        logger.error(f"Scoring error: {e}", exc_info=True)
        raise HTTPException(status_code=500, detail=f"Scoring failed: {str(e)}")

