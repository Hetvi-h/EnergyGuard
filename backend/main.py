"""
main.py — EnergyGuard India FastAPI application entry point.

Responsibilities:
- App factory with CORS, lifespan events
- APScheduler background task (RSS refresh every 30 minutes)
- Router registration
"""

import asyncio
import logging
import os
import sys
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager

# --- STARTUP ENVIRONMENT CHECK ---
current_exe = sys.executable.lower()
print(f"Startup check: Active Python executable is {sys.executable}")
if "venv" not in current_exe and ".venv" not in current_exe:
    print("\n" + "="*70)
    print("FATAL ERROR: Wrong Python Environment!")
    print(f"You are running EnergyGuard using: {sys.executable}")
    print("This will cause numpy/pandas binary incompatibilities and other dependency issues.")
    print("Please use the 'start_backend.bat' script at the project root, or explicitly run:")
    print("    backend\\venv\\Scripts\\python.exe -m uvicorn main:app --reload")
    print("="*70 + "\n")
    sys.exit(1)
# ---------------------------------

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from dotenv import load_dotenv

from routers.news import router as news_router
from routers.forensics import router as forensics_router
from routers.monitor import router as monitor_router
from routers.investigation import router as investigation_router
from routers.audit import router as audit_router, log_audit_event
from middleware.rate_limiter import RateLimiterMiddleware
from services.news_service import fetch_all_feeds
from db.supabase_client import get_supabase

from pathlib import Path
env_path = Path(__file__).resolve().parent / ".env"
load_dotenv(dotenv_path=env_path)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)

scheduler = AsyncIOScheduler()


async def _scheduled_refresh():
    """APScheduler job: fetch all feeds and persist to Supabase."""
    logger.info("Scheduled RSS refresh triggered")
    try:
        articles = await fetch_all_feeds()
        logger.info("Scheduled refresh complete — %d articles stored", len(articles))
    except Exception as exc:
        logger.error("Scheduled refresh failed: %s", exc)

async def _daily_cleanup():
    """APScheduler job: cleanup articles older than 30 days."""
    logger.info("Daily DB cleanup triggered")
    try:
        sb = get_supabase()
        thirty_days_ago = (datetime.now(timezone.utc) - timedelta(days=30)).isoformat()
        res = sb.table("news_articles").delete().lt("created_at", thirty_days_ago).execute()
        deleted_count = len(res.data) if res.data else 0
        logger.info("Daily cleanup complete — %d old articles deleted", deleted_count)
    except Exception as exc:
        logger.error("Daily cleanup failed: %s", exc)


def _discover_new_plants() -> None:
    """APScheduler job (weekly): download latest NPP XLS and register new plants."""
    logger.info("Plant discovery job triggered")
    try:
        from scripts.collect_lstm_data import download_npp_monthly
        from datetime import date
        import difflib
        today = date.today()
        records = download_npp_monthly(today.year, today.month) or []
        if not records:
            logger.info("Plant discovery: no NPP data for current month yet, skipping")
            return
        sb = get_supabase()
        existing = sb.table("plant_registry").select("plant_name").limit(6000).execute()
        existing_names = {r["plant_name"].lower() for r in (existing.data or [])}
        new_count = 0
        for rec in records:
            name = rec.get("plant_name", "")
            if not name:
                continue
            matches = difflib.get_close_matches(name.lower(), list(existing_names), n=1, cutoff=0.85)
            if not matches:
                from uuid import uuid4
                from supabase import create_client
                import os
                sb_w = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
                sb_w.table("plant_registry").insert({
                    "plant_id": f"EG_AUTO_{uuid4().hex[:8].upper()}",
                    "plant_name": name,
                    "state": rec.get("state"),
                    "data_source": "NPP_autodiscovery",
                    "location_accuracy": "unknown",
                }).execute()
                existing_names.add(name.lower())
                new_count += 1
        logger.info("Plant discovery: %d new plants registered", new_count)
    except Exception as exc:
        logger.error("Plant discovery failed: %s", exc)


def _rescore_all_plants() -> None:
    """APScheduler job (monthly): re-score all registry plants with XGBoost."""
    logger.info("Monthly re-scoring job triggered")
    try:
        from ml.fraud_scorer import score_plant
        import os
        from supabase import create_client
        sb_r = get_supabase()
        res = sb_r.table("plant_registry").select("*").limit(6000).execute()
        plants = res.data or []
        if not plants:
            logger.info("Re-scoring: no plants found")
            return
        sb_w = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
        updates = []
        for plant in plants:
            try:
                result = score_plant(plant)
                updates.append({"plant_id": plant["plant_id"], "fraud_score": result["fraud_score"]})
            except Exception:
                pass
        chunk_size = 500
        for i in range(0, len(updates), chunk_size):
            sb_w.table("plant_registry").upsert(updates[i:i+chunk_size], on_conflict="plant_id").execute()
        logger.info("Re-scoring complete: %d plants updated", len(updates))
    except FileNotFoundError:
        logger.warning("Re-scoring skipped: XGBoost model not trained yet")
    except Exception as exc:
        logger.error("Re-scoring failed: %s", exc)


async def _flag_news_mentions() -> None:
    """APScheduler job (daily): match recent news articles against plant registry."""
    logger.info("News flagging job triggered")
    try:
        import difflib
        import os
        from supabase import create_client
        sb = get_supabase()
        # Fetch articles added in last 24 hours
        since = (datetime.now(timezone.utc) - timedelta(days=1)).isoformat()
        articles_res = sb.table("news_articles").select(
            "id,title,description,sentiment_tag"
        ).gte("created_at", since).limit(200).execute()
        articles = articles_res.data or []
        if not articles:
            return
        # Load plant names + owners
        reg_res = sb.table("plant_registry").select("plant_id,plant_name,owner").limit(6000).execute()
        plants = reg_res.data or []
        plant_names = [p.get("plant_name", "").lower() for p in plants]
        owner_names = [(p.get("owner") or "").lower() for p in plants]
        fraud_tags = {"fraud", "investigation", "arrest", "scam", "penalty", "blacklist"}
        alerts = []
        sb_w = create_client(os.getenv("SUPABASE_URL"), os.getenv("SUPABASE_SERVICE_KEY"))
        for article in articles:
            tag = (article.get("sentiment_tag") or "").lower()
            if not any(ft in tag for ft in fraud_tags):
                continue
            text = f"{article.get('title', '')} {article.get('description', '')}".lower()
            for i, plant in enumerate(plants):
                pn = plant_names[i]
                on = owner_names[i]
                if (pn and difflib.SequenceMatcher(None, pn, text[:200]).ratio() > 0.4) or \
                   (on and on in text):
                    alerts.append({
                        "plant_id": plant["plant_id"],
                        "alert_type": "news_mention",
                        "alert_data": {"article_id": article["id"], "sentiment_tag": tag},
                        "severity": "high" if "arrest" in tag or "fraud" in tag else "medium",
                    })
        if alerts:
            sb_w.table("plant_alerts").insert(alerts).execute()
        logger.info("News flagging: %d alerts created from %d articles", len(alerts), len(articles))
    except Exception as exc:
        logger.error("News flagging failed: %s", exc)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: schedule RSS jobs. Shutdown: stop scheduler."""
    logger.info("EnergyGuard India backend starting up…")

    from routers.forensics import _load_plant_cache, _compute_all_plant_scores_fast
    asyncio.create_task(asyncio.to_thread(_load_plant_cache))
    asyncio.create_task(asyncio.to_thread(_compute_all_plant_scores_fast))

    # Schedule auto-refresh every 30 minutes
    scheduler.add_job(
        _scheduled_refresh,
        trigger="interval",
        minutes=30,
        id="rss_refresh",
        replace_existing=True,
    )
    scheduler.start()
    logger.info("APScheduler started — RSS auto-refresh every 30 minutes")

    # Do an initial fetch in the background so DB has data immediately
    asyncio.create_task(_scheduled_refresh())
    
    # Schedule daily cleanup
    scheduler.add_job(
        _daily_cleanup,
        trigger="interval",
        hours=24,
        id="db_cleanup",
        replace_existing=True,
    )
    asyncio.create_task(_daily_cleanup())

    # Weekly: auto-discover new plants from NPP (Monday 02:00 UTC)
    scheduler.add_job(
        _discover_new_plants,
        trigger="cron",
        day_of_week="mon",
        hour=2,
        id="plant_discovery",
        replace_existing=True,
    )

    # Monthly: re-score all plants with XGBoost (1st of month, 03:00 UTC)
    scheduler.add_job(
        _rescore_all_plants,
        trigger="cron",
        day=1,
        hour=3,
        id="monthly_rescoring",
        replace_existing=True,
    )

    # Daily: flag news mentions against plant registry (06:00 UTC)
    scheduler.add_job(
        _flag_news_mentions,
        trigger="cron",
        hour=6,
        id="daily_news_flag",
        replace_existing=True,
    )

    yield

    # Shutdown
    scheduler.shutdown(wait=False)
    logger.info("EnergyGuard India backend shutting down…")


app = FastAPI(
    title="EnergyGuard India API",
    description="AI-powered renewable energy fraud detection platform — Phase 2",
    version="2.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:3001,http://127.0.0.1:3000,http://127.0.0.1:3001,http://localhost:8000,http://127.0.0.1:8000",
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins if allowed_origins else ["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.add_middleware(RateLimiterMiddleware, max_requests=120, window_seconds=60)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(news_router)
app.include_router(forensics_router)
app.include_router(monitor_router)
app.include_router(investigation_router)
app.include_router(audit_router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "energyguard-india-api", "version": "1.0.0"}
