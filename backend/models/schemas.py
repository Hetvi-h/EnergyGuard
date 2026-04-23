from pydantic import BaseModel
from typing import Optional
from datetime import datetime


class NewsArticle(BaseModel):
    id: Optional[str] = None
    title: str
    description: Optional[str] = None
    url: str
    source: str
    published_at: Optional[datetime] = None
    energy_type: Optional[str] = None
    sentiment_tag: Optional[str] = None
    state_mentioned: Optional[str] = None
    relevance_score: int = 0
    created_at: Optional[datetime] = None

    class Config:
        from_attributes = True


class NewsStats(BaseModel):
    total_today: int
    solar_count: int
    wind_count: int
    biofuel_count: int
    market_count: int
    investigation_count: int
    arrest_count: int
    verdict_count: int
    regulatory_count: int
    states_covered: int
    states_list: list[str]
