"""
news.py — FastAPI router for /api/news endpoints.
"""

import asyncio
import logging
from fastapi import APIRouter, HTTPException, BackgroundTasks
from services.news_service import fetch_all_feeds, get_news_from_db, get_stats_from_db

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/news", tags=["news"])

# In-memory last-refresh timestamp (float, unix epoch)
_last_refresh_at: float = 0.0


@router.get("")
async def get_news(background_tasks: BackgroundTasks):
    """
    Returns all news articles from Supabase (sorted newest-first).
    Triggers a background live refresh if DB is empty.
    """
    articles = get_news_from_db()
    if not articles:
        # DB is empty — do a live fetch synchronously so user gets data
        try:
            articles = await fetch_all_feeds()
        except Exception as exc:
            logger.error("Live fetch failed: %s", exc)
            raise HTTPException(
                status_code=503,
                detail="No articles available and live fetch failed. Check backend logs.",
            )
    return {"articles": articles, "count": len(articles)}


@router.post("/refresh")
async def refresh_news():
    """
    Manually trigger a live RSS fetch + Supabase upsert.
    Used by the frontend manual refresh button.
    """
    global _last_refresh_at
    try:
        articles = await fetch_all_feeds()
        import time
        _last_refresh_at = time.time()
        return {"refreshed": True, "count": len(articles)}
    except Exception as exc:
        logger.error("Manual refresh failed: %s", exc)
        raise HTTPException(status_code=503, detail=str(exc))


@router.get("/stats")
async def get_stats():
    """Returns article counts broken down by energy type, sentiment and state."""
    stats = get_stats_from_db()
    return stats
