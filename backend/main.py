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
from datetime import datetime, timedelta, timezone
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from apscheduler.schedulers.asyncio import AsyncIOScheduler
from dotenv import load_dotenv

from routers.news import router as news_router
from routers.forensics import router as forensics_router
from services.news_service import fetch_all_feeds
from db.supabase_client import get_supabase

load_dotenv()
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
        # sql: DELETE FROM news_articles WHERE created_at < NOW() - INTERVAL '30 days';
        res = sb.table("news_articles").delete().lt("created_at", thirty_days_ago).execute()
        
        deleted_count = len(res.data) if res.data else 0
        logger.info("Daily cleanup complete — %d old articles deleted", deleted_count)
    except Exception as exc:
        logger.error("Daily cleanup failed: %s", exc)

@asynccontextmanager
async def lifespan(app: FastAPI):
    """Startup: schedule RSS jobs. Shutdown: stop scheduler."""
    logger.info("EnergyGuard India backend starting up…")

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
    # Run initial cleanup on startup
    asyncio.create_task(_daily_cleanup())

    yield

    # Shutdown
    scheduler.shutdown(wait=False)
    logger.info("EnergyGuard India backend shutting down…")


app = FastAPI(
    title="EnergyGuard India API",
    description="AI-powered renewable energy fraud detection platform — Phase 1",
    version="1.0.0",
    lifespan=lifespan,
)

# ── CORS ──────────────────────────────────────────────────────────────────────
raw_origins = os.getenv(
    "ALLOWED_ORIGINS",
    "http://localhost:3000,http://localhost:3001",
)
allowed_origins = [o.strip() for o in raw_origins.split(",") if o.strip()]

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Routers ───────────────────────────────────────────────────────────────────
app.include_router(news_router)
app.include_router(forensics_router)


@app.get("/health")
async def health():
    return {"status": "ok", "service": "energyguard-india-api", "version": "1.0.0"}
