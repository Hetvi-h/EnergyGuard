from fastapi import APIRouter, HTTPException, Query
from pydantic import BaseModel, Field
import httpx
import logging
from datetime import datetime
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

class PmaxResponse(BaseModel):
    p_max_kwh: float
    fraud_ratio: float
    verdict: str
    irradiance: float
    temperature: float
    nasa_data_date: str
    explanation: str

@router.post("/pmax", response_model=PmaxResponse)
async def calculate_pmax(req: PmaxRequest):
    # NASA POWER API
    url = "https://power.larc.nasa.gov/api/temporal/daily/point"
    params = {
        "parameters": "ALLSKY_SFC_SW_DWN,T2M",
        "community": "RE",
        "longitude": req.longitude,
        "latitude": req.latitude,
        "start": req.date,
        "end": req.date,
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
        # Data format: properties.parameter.ALLSKY_SFC_SW_DWN.YYYYMMDD
        irradiance_dict = data["properties"]["parameter"]["ALLSKY_SFC_SW_DWN"]
        temp_dict = data["properties"]["parameter"]["T2M"]
        
        # NASA API usually returns the exact date requested as the key
        i_val = irradiance_dict.get(req.date)
        t_val = temp_dict.get(req.date)

        if i_val is None or t_val is None or i_val == -999.0 or t_val == -999.0:
            raise HTTPException(status_code=400, detail=f"NASA data unavailable for date {req.date}. Try an older date.")

        irradiance = float(i_val)
        temperature = float(t_val)
    except KeyError:
        raise HTTPException(status_code=500, detail="Unexpected response format from NASA POWER API")
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error parsing NASA data: {e}")
        raise HTTPException(status_code=500, detail="Error processing NASA data")

    # The formula: P_max = A × η × I × (1 - β × (Tc - Tref))
    # A = capacity_mw × 1,000,000 / 200
    # η = 0.18
    # β = 0.004
    # Tc = T2M + 25
    # Tref = 25
    area = (req.capacity_mw * 1_000_000) / 200.0
    eta = 0.18
    beta = 0.004
    tc = temperature + 25
    tref = 25
    
    p_max_kwh = area * eta * irradiance * (1 - beta * (tc - tref))

    if p_max_kwh <= 0:
        fraud_ratio = 999.0 # Prevent division by zero or negative ratio
    else:
        fraud_ratio = req.claimed_kwh / p_max_kwh

    if fraud_ratio < 1.1:
        verdict = "CLEAR"
    elif fraud_ratio < 1.3:
        verdict = "SUSPICIOUS"
    else:
        verdict = "FRAUD"
        
    explanation = (
        f"Based on NASA satellite data for {req.date}, the location received {irradiance} kWh/m²/day of irradiance "
        f"at an average temperature of {temperature}°C. Given the plant's {req.capacity_mw} MW capacity, the theoretical "
        f"maximum generation is {p_max_kwh:,.0f} kWh. The claimed generation of {req.claimed_kwh:,.0f} kWh is "
        f"{(fraud_ratio*100):.1f}% of the theoretical maximum."
    )

    return PmaxResponse(
        p_max_kwh=p_max_kwh,
        fraud_ratio=fraud_ratio,
        verdict=verdict,
        irradiance=irradiance,
        temperature=temperature,
        nasa_data_date=req.date,
        explanation=explanation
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
