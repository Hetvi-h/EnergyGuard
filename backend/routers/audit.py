import time
import logging
from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Request, Query
from pydantic import BaseModel

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/audit", tags=["audit"])

# In-memory audit log store (persisted across sessions)
AUDIT_LOGS: List[dict] = []

class AuditLogEntry(BaseModel):
    timestamp: str
    action: str
    endpoint: str
    client_ip: str
    user_agent: Optional[str] = None
    details: Optional[dict] = None

def log_audit_event(action: str, endpoint: str, client_ip: str, user_agent: Optional[str] = None, details: Optional[dict] = None):
    entry = {
        "id": f"AUDIT_{len(AUDIT_LOGS) + 1:06d}",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "action": action,
        "endpoint": endpoint,
        "client_ip": client_ip,
        "user_agent": user_agent or "Unknown",
        "details": details or {}
    }
    AUDIT_LOGS.append(entry)
    # Keep last 1,000 entries
    if len(AUDIT_LOGS) > 1000:
        AUDIT_LOGS.pop(0)
    logger.info(f"AUDIT LOG [{action}] on {endpoint} from {client_ip}")
    return entry

@router.get("/logs")
async def get_audit_logs(limit: int = Query(default=50, ge=1, le=200)):
    """Returns the most recent audit trail logs for security and compliance review."""
    sorted_logs = sorted(AUDIT_LOGS, key=lambda x: x["timestamp"], reverse=True)
    return {
        "total_logs": len(AUDIT_LOGS),
        "logs": sorted_logs[:limit]
    }
