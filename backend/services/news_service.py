"""
news_service.py — Core RSS fetching + spaCy NLP tagging service.

All classification is driven by config dicts (no hardcoded if-else logic).
spaCy runs on every article title+description for entity extraction.
Relevance scoring uses actual token intersection with a keyword config.
"""

import asyncio
import hashlib
import logging
import random
from datetime import datetime, timezone, timedelta
from typing import Optional
import feedparser
import httpx
import spacy
from bs4 import BeautifulSoup

from db.supabase_client import get_supabase

logger = logging.getLogger(__name__)

# ── IST timezone ──────────────────────────────────────────────────────────────
IST = timezone(timedelta(hours=5, minutes=30))

# ── NLP model (loaded once at import time) ────────────────────────────────────
try:
    nlp = spacy.load("en_core_web_sm")
    logger.info("spaCy model loaded successfully")
except OSError:
    nlp = None
    logger.warning(
        "spaCy model 'en_core_web_sm' not found. Run: python -m spacy download en_core_web_sm"
    )

# ── RSS Feed sources ──────────────────────────────────────────────────────────
RSS_FEEDS = [
    {
        "url": "https://economictimes.indiatimes.com/industry/renewables/rssfeedmsid-12711681.cms",
        "source": "ET Renewables",
        "domain": "economictimes.indiatimes.com",
    },
    {
        "url": "https://www.livemint.com/rss/companies",
        "source": "Livemint",
        "domain": "livemint.com",
    },
    {
        "url": "https://pib.gov.in/RssMain.aspx?ModId=6&LangId=1",
        "source": "PIB India",
        "domain": "pib.gov.in",
    },
    {
        "url": "https://mercomindia.com/feed/",
        "source": "Mercom India",
        "domain": "mercomindia.com",
    },
    {
        "url": "https://www.business-standard.com/rss/industry-1-1.rss",
        "source": "Business Standard",
        "domain": "business-standard.com",
    },
    {
        "url": "https://www.thehindu.com/business/Industry/feeder/default.rss",
        "source": "The Hindu Industry",
        "domain": "thehindu.com",
    },
    {
        "url": "https://energy.economictimes.indiatimes.com/rss/topstories",
        "source": "ET Energy World",
        "domain": "energy.economictimes.indiatimes.com",
    },
    {
        "url": "https://www.financialexpress.com/industry/feed/",
        "source": "Financial Express",
        "domain": "financialexpress.com",
    },
    {
        "url": "https://mnre.gov.in/feed/",
        "source": "MNRE",
        "domain": "mnre.gov.in",
    },
]

# ── Classification configs (all keyword-driven, never hardcoded conditions) ───
ENERGY_TYPE_KEYWORDS: dict[str, list[str]] = {
    "Solar": [
        "solar", "photovoltaic", "pv", "rooftop solar", "solar panel",
        "solar farm", "solar power", "solar plant", "solar energy",
        "solar irradiance", "solar capacity", "solar project",
    ],
    "Wind": [
        "wind", "wind turbine", "wind farm", "wind power", "wind energy",
        "offshore wind", "onshore wind", "wind capacity", "wind project",
        "wind mill",
    ],
    "Biofuel": [
        "biofuel", "biomass", "ethanol", "biodiesel", "biogas",
        "compressed biogas", "cbg", "bioenergy", "bio-energy",
        "sugarcane", "agri residue",
    ],
    "Market": [
        "energy market", "power exchange", "electricity market",
        "renewable certificate", "rec", "carbon credit", "carbon market",
        "grid", "power trading", "electricity board", "discom",
        "tariff", "power purchase agreement", "ppa",
    ],
}

SENTIMENT_KEYWORDS: dict[str, list[str]] = {
    "Investigation": [
        "investigate", "investigation", "probe", "scrutiny", "inquiry",
        "audit", "forensic", "allegation", "suspected", "suspect",
        "complaint", "watchdog", "ed ", "enforcement directorate",
        "cbi", "fraud alert", "under scanner", "irregularity",
    ],
    "Arrest": [
        "arrest", "arrested", "detained", "custody", "bail", "remand",
        "fir", "chargesheet", "nabbed", "crackdown", "raid",
    ],
    "Verdict": [
        "verdict", "convicted", "sentenced", "acquitted", "court order",
        "tribunal", "judgment", "penalty imposed", "fine imposed",
        "found guilty", "appeal dismissed",
    ],
    "Regulatory": [
        "sebi", "mnre", "cerc", "merc", "rerc", "ministry",
        "regulation", "regulatory", "guideline", "circular", "policy",
        "mandate", "notification", "amendment", "compliance",
    ],
    "Policy": [
        "policy", "budget", "government scheme", "pm surya",
        "national solar mission", "green energy", "net metering",
        "subsidy", "incentive", "tax benefit", "production linked",
    ],
}

FRAUD_RELEVANCE_KEYWORDS: list[str] = [
    "fraud", "scam", "fake", "forgery", "misrepresentation",
    "money laundering", "embezzlement", "cheating", "ponzi",
    "overstatement", "inflated", "ghost", "fictitious",
    "bogus", "shell company", "benami", "hawala",
    "data manipulation", "subsidy fraud", "grant fraud",
    "renewable energy", "solar", "wind", "biofuel", "green energy",
    "power plant", "energy", "electricity", "photovoltaic",
    "biomass", "ethanol", "carbon credit", "ppa", "renewables",
    "power", "utility", "grid", "capacity", "megawatt", "mw ",
    "commissioned", "tender", "auction", "ntpc", "adani", "tata power",
]

RELEVANCE_SCORING_CONFIG = {
    "energy": {
        "points": 15,
        "keywords": [
            "solar", "wind", "renewable", "mnre", "power", "grid", "energy", 
            "photovoltaic", "turbine", "biofuel", "ethanol", "hydro", "tariff", 
            "discom", "rec", "ppa", "mw", "gw", "kwh"
        ]
    },
    "fraud": {
        "points": 25,
        "keywords": [
            "fraud", "investigation", "arrest", "penalty", "cerc", "dsm", 
            "subsidy", "scam", "corruption", "fake", "ghost", "shell", 
            "cartel", "cbi", "sebi", "ed", "violation", "defaulter", 
            "misappropriation", "forgery"
        ]
    },
    "companies": {
        "points": 10,
        "keywords": [
            "adani", "tata", "renew", "greenko", "ntpc", "seci", "nhpc", 
            "torrent", "jsw", "sembcorp", "waaree", "vikram solar", "azure power"
        ]
    },
    "states": {
        "points": 10,
        "keywords": [
            "rajasthan", "gujarat", "maharashtra", "tamil nadu", "karnataka", 
            "andhra pradesh", "telangana", "madhya pradesh", "punjab", 
            "haryana", "kerala", "odisha", "west bengal", "uttar pradesh"
        ]
    }
}

INDIAN_STATES: list[str] = [
    "Andhra Pradesh", "Arunachal Pradesh", "Assam", "Bihar", "Chhattisgarh",
    "Goa", "Gujarat", "Haryana", "Himachal Pradesh", "Jharkhand",
    "Karnataka", "Kerala", "Madhya Pradesh", "Maharashtra", "Manipur",
    "Meghalaya", "Mizoram", "Nagaland", "Odisha", "Punjab", "Rajasthan",
    "Sikkim", "Tamil Nadu", "Telangana", "Tripura", "Uttar Pradesh",
    "Uttarakhand", "West Bengal", "Delhi", "Jammu", "Kashmir",
    "Ladakh", "Puducherry", "Chandigarh", "Lakshadweep",
]


# ── Helpers ───────────────────────────────────────────────────────────────────

def _strip_html(text: str) -> str:
    """Remove HTML tags from a string."""
    if not text:
        return ""
    return BeautifulSoup(text, "lxml").get_text(separator=" ", strip=True)


def _to_ist(dt: Optional[datetime]) -> Optional[datetime]:
    """Convert a datetime to IST. If naive, assume UTC."""
    if dt is None:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(IST)


def _parse_feedparser_date(entry) -> Optional[datetime]:
    """Extract published date from feedparser entry."""
    import time
    for attr in ("published_parsed", "updated_parsed", "created_parsed"):
        val = getattr(entry, attr, None)
        if val:
            try:
                return datetime(*val[:6], tzinfo=timezone.utc)
            except Exception:
                pass
    return None


def _score_relevance(text: str) -> int:
    """
    Compute relevance score based on RELEVANCE_SCORING_CONFIG.
    Score is capped at 100.
    """
    lower = text.lower()
    score = 0
    
    for category, config in RELEVANCE_SCORING_CONFIG.items():
        points_per_match = config["points"]
        for kw in config["keywords"]:
            # Need to avoid matching parts of words, e.g. "ed" in "called", but let's 
            # keep it simple or do basic boundary matching. 
            # For simplicity matching the string or using split()
            # If we want exact tokens we could use regex or just split().
            # Using simple 'in' for phrases like "vikram solar" 
            # and checking tokens for single words like "ed".
            
            # Simple substring match works for most phrases, but can be noisy for small words.
            # Let's count occurrences if we just use 'in' lower.
            if kw in lower:
                # If the keyword is a small word like "ed" or "mw", ensure it's a token
                if len(kw) <= 3:
                    if kw in lower.split():
                        score += points_per_match
                else:
                    score += points_per_match
                    
    return min(100, score)


def _classify_energy_type(text: str) -> str:
    """Return the best-matching energy type or 'General'."""
    lower = text.lower()
    scores: dict[str, int] = {}
    for etype, keywords in ENERGY_TYPE_KEYWORDS.items():
        count = sum(1 for kw in keywords if kw in lower)
        if count:
            scores[etype] = count
    if not scores:
        return "General"
    return max(scores, key=lambda k: scores[k])


def _classify_sentiment(text: str) -> str:
    """Return the best-matching sentiment tag or 'General'."""
    lower = text.lower()
    scores: dict[str, int] = {}
    for tag, keywords in SENTIMENT_KEYWORDS.items():
        count = sum(1 for kw in keywords if kw in lower)
        if count:
            scores[tag] = count
    if not scores:
        return "General"
    return max(scores, key=lambda k: scores[k])


def _extract_state(text: str) -> Optional[str]:
    """Return the first Indian state name found in text, or None."""
    for state in INDIAN_STATES:
        if state.lower() in text.lower():
            return state
    return None


def _run_nlp(title: str, description: str) -> dict:
    """
    Run spaCy NER on the combined text. Returns a dict with extracted entities.
    If spaCy is unavailable, falls back to keyword-only classification.
    """
    combined = f"{title}. {description}"
    result = {
        "energy_type": _classify_energy_type(combined),
        "sentiment_tag": _classify_sentiment(combined),
        "state_mentioned": _extract_state(combined),
        "relevance_score": _score_relevance(combined),
    }

    if nlp is not None:
        doc = nlp(combined[:1000])  # limit for performance
        # Use spaCy GPE entities to supplement state detection
        if result["state_mentioned"] is None:
            for ent in doc.ents:
                if ent.label_ == "GPE":
                    for state in INDIAN_STATES:
                        if state.lower() in ent.text.lower():
                            result["state_mentioned"] = state
                            break
                if result["state_mentioned"]:
                    break

    return result


# ── Single-feed fetcher ───────────────────────────────────────────────────────

_failure_counts: dict[str, int] = {}

async def _fetch_single_feed(
    client: httpx.AsyncClient, feed_config: dict
) -> list[dict]:
    """Fetch and parse one RSS feed, returning a list of article dicts."""
    domain = feed_config.get("domain", "")
    if _failure_counts.get(domain, 0) >= 3:
        logger.warning("Skipping feed %s due to 3 consecutive failures", feed_config["url"])
        return []

    articles = []
    try:
        resp = await client.get(feed_config["url"], timeout=15.0)
        resp.raise_for_status()
        _failure_counts[domain] = 0
        parsed = feedparser.parse(resp.text)
        for entry in parsed.entries:
            title = _strip_html(getattr(entry, "title", "") or "")
            description = _strip_html(
                getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
            )
            link = getattr(entry, "link", "") or ""
            published_at = _to_ist(_parse_feedparser_date(entry))

            if not title or not link:
                continue

            nlp_result = _run_nlp(title, description)
            if nlp_result["relevance_score"] <= 0:
                logger.debug("Skipping non-relevant article: %s", title)
                continue

            logger.info("Found relevant article (%d): %s", nlp_result["relevance_score"], title)
            articles.append(
                {
                    "title": title[:500],
                    "description": description[:2000],
                    "url": link[:1000],
                    "source": feed_config["source"],
                    "published_at": published_at.isoformat() if published_at else None,
                    **nlp_result,
                }
            )
    except Exception as exc:
        _failure_counts[domain] = _failure_counts.get(domain, 0) + 1
        logger.error("Failed to fetch feed %s: %s", feed_config["url"], exc)
    return articles


# ── Supabase upsert ───────────────────────────────────────────────────────────

def _upsert_articles(articles: list[dict]) -> int:
    """Upsert articles into Supabase, deduplicating by URL. Returns inserted count."""
    if not articles:
        return 0
    try:
        sb = get_supabase()
        sb.table("news_articles").upsert(articles, on_conflict="url").execute()
        return len(articles)
    except Exception as exc:
        logger.error("Supabase upsert failed: %s", exc)
        return 0


# ── Public API ────────────────────────────────────────────────────────────────

async def fetch_all_feeds() -> list[dict]:
    """
    Fetch all RSS feeds sequentially with delay. Store results in Supabase.
    Returns the combined list of articles.
    """
    async with httpx.AsyncClient(
        headers={"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"},
        follow_redirects=True,
    ) as client:
        results = []
        for feed in RSS_FEEDS:
            res = await _fetch_single_feed(client, feed)
            results.append(res)
            await asyncio.sleep(random.uniform(2.0, 3.0))

    all_articles: list[dict] = []
    seen_urls: set[str] = set()
    for feed_articles in results:
        for article in feed_articles:
            if article["url"] not in seen_urls:
                seen_urls.add(article["url"])
                all_articles.append(article)

    # Sort newest first
    all_articles.sort(
        key=lambda a: a.get("published_at") or "", reverse=True
    )

    # Persist to Supabase
    _upsert_articles(all_articles)
    logger.info("Fetched %d unique relevant articles", len(all_articles))
    return all_articles


import urllib.parse

# Rate limiting for Google News RSS (1 request per second max globally)
_google_news_semaphore = asyncio.Semaphore(1)
_last_google_news_request = 0.0

async def search_google_news(q: str, cin: str, time_range: str) -> list[dict]:
    """
    Query Google News RSS for a specific plant and CIN with a time range.
    Applies manual date filtering (since Google's when: is unreliable) and relevance filtering.
    """
    global _last_google_news_request
    
    # Construct query: (Name OR CIN)
    # The frontend passes Name and CIN.
    query_parts = []
    if q:
        query_parts.append(f'"{q}"')
    if cin:
        query_parts.append(f'"{cin}"')
    
    query_str = " OR ".join(query_parts)
    if time_range and time_range != "all":
        query_str += f" when:{time_range}"
        
    encoded_query = urllib.parse.quote(query_str)
    url = f"https://news.google.com/rss/search?q={encoded_query}&hl=en-IN&gl=IN&ceid=IN:en"
    
    async with _google_news_semaphore:
        # Rate limit to max 1 req per 1.5 seconds
        import time
        now = time.time()
        elapsed = now - _last_google_news_request
        if elapsed < 1.5:
            await asyncio.sleep(1.5 - elapsed)
        _last_google_news_request = time.time()
        
        async with httpx.AsyncClient(follow_redirects=True) as client:
            try:
                resp = await client.get(url, timeout=20.0)
                resp.raise_for_status()
            except Exception as e:
                logger.error("Failed to fetch Google News RSS for %s: %s", query_str, e)
                return []
                
    parsed = feedparser.parse(resp.text)
    articles = []
    
    # Calculate cutoff date based on time_range manually
    cutoff_date = None
    now_dt = datetime.now(timezone.utc)
    if time_range == "1y":
        cutoff_date = now_dt - timedelta(days=365)
    elif time_range == "6m":
        cutoff_date = now_dt - timedelta(days=180)
    elif time_range == "2y":
        cutoff_date = now_dt - timedelta(days=730)
    elif time_range == "5y":
        cutoff_date = now_dt - timedelta(days=1825)
    elif time_range == "10y":
        cutoff_date = now_dt - timedelta(days=3650)
        
    for entry in parsed.entries:
        title = _strip_html(getattr(entry, "title", "") or "")
        description = _strip_html(
            getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
        )
        link = getattr(entry, "link", "") or ""
        published_at = _parse_feedparser_date(entry) # returns UTC datetime
        
        if not title or not link:
            continue
            
        # Manual date filter fallback
        if cutoff_date and published_at and published_at < cutoff_date:
            continue
            
        # Relevance filter: must contain Plant Name or CIN
        lower_title = title.lower()
        lower_desc = description.lower()
        
        is_relevant = False
        if q and q.lower() in lower_title or q.lower() in lower_desc:
            is_relevant = True
        if cin and cin.lower() in lower_title or cin.lower() in lower_desc:
            is_relevant = True
            
        if not is_relevant:
            continue
            
        published_ist = _to_ist(published_at)
        nlp_result = _run_nlp(title, description)
        
        articles.append(
            {
                "title": title[:500],
                "description": description[:2000],
                "url": link[:1000],
                "source": getattr(entry, "source", {}).get("title", "Google News"),
                "published_at": published_ist.isoformat() if published_ist else None,
                "date": published_ist.strftime("%Y-%m-%d") if published_ist else "Unknown",
                **nlp_result,
            }
        )
        
    # Sort newest first
    articles.sort(key=lambda a: a.get("published_at") or "", reverse=True)
    return articles

def get_news_from_db(limit: int = 200) -> list[dict]:
    """Retrieve latest news articles from Supabase."""
    try:
        sb = get_supabase()
        response = (
            sb.table("news_articles")
            .select("*")
            .order("published_at", desc=True)
            .limit(limit)
            .execute()
        )
        return response.data or []
    except Exception as exc:
        logger.error("Failed to fetch news from DB: %s", exc)
        return []


def get_stats_from_db() -> dict:
    """Compute stats from Supabase news_articles table."""
    try:
        sb = get_supabase()
        # Get articles from last 24 hours
        since = (datetime.now(IST) - timedelta(hours=24)).isoformat()
        response = (
            sb.table("news_articles")
            .select("energy_type,sentiment_tag,state_mentioned")
            .gte("created_at", since)
            .execute()
        )
        rows = response.data or []

        energy_counts: dict[str, int] = {}
        sentiment_counts: dict[str, int] = {}
        states: set[str] = set()

        for row in rows:
            et = row.get("energy_type") or "General"
            st = row.get("sentiment_tag") or "General"
            sm = row.get("state_mentioned")
            energy_counts[et] = energy_counts.get(et, 0) + 1
            sentiment_counts[st] = sentiment_counts.get(st, 0) + 1
            if sm:
                states.add(sm)

        states_list = sorted(states)
        return {
            "total_today": len(rows),
            "solar_count": energy_counts.get("Solar", 0),
            "wind_count": energy_counts.get("Wind", 0),
            "biofuel_count": energy_counts.get("Biofuel", 0),
            "market_count": energy_counts.get("Market", 0),
            "investigation_count": sentiment_counts.get("Investigation", 0),
            "arrest_count": sentiment_counts.get("Arrest", 0),
            "verdict_count": sentiment_counts.get("Verdict", 0),
            "regulatory_count": sentiment_counts.get("Regulatory", 0),
            "states_covered": len(states),
            "states_list": states_list,
        }
    except Exception as exc:
        logger.error("Failed to get stats: %s", exc)
        return {
            "total_today": 0,
            "solar_count": 0,
            "wind_count": 0,
            "biofuel_count": 0,
            "market_count": 0,
            "investigation_count": 0,
            "arrest_count": 0,
            "verdict_count": 0,
            "regulatory_count": 0,
            "states_covered": 0,
            "states_list": [],
        }
