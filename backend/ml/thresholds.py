"""
thresholds.py — Shared risk level thresholds across EnergyGuard.
Ensures identical risk categorization across inference, monitoring, and diagnostics.
"""

from typing import Optional

RISK_THRESHOLD_LOW = 0.30
RISK_THRESHOLD_MEDIUM = 0.55
RISK_THRESHOLD_HIGH = 0.75


def get_risk_level(score: Optional[float]) -> str:
    """Return categorical risk level string ('LOW', 'MEDIUM', 'HIGH', 'CRITICAL') for a fraud score."""
    if score is None:
        return "LOW"
    try:
        s = float(score)
    except (ValueError, TypeError):
        return "LOW"

    if s >= RISK_THRESHOLD_HIGH:
        return "CRITICAL"
    elif s >= RISK_THRESHOLD_MEDIUM:
        return "HIGH"
    elif s >= RISK_THRESHOLD_LOW:
        return "MEDIUM"
    else:
        return "LOW"
