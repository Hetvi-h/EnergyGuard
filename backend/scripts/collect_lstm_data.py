#!/usr/bin/env python3
"""
collect_lstm_data.py — Collect monthly generation data from Indian energy sources.

Sources:
  1. NPP (National Power Portal) — monthly XLS files Jan 2018 → now
  2. MERIT India — STUB (needs browser DevTools reverse engineering)
  3. CEA (Central Electricity Authority) — daily state aggregates STUB

Usage (run from backend/ directory):
    python scripts/collect_lstm_data.py [--from-year YYYY] [--to-year YYYY]

Env vars:
    SUPABASE_URL, SUPABASE_SERVICE_KEY
"""

import os, sys, io, logging, argparse
from datetime import date, datetime
from dateutil.relativedelta import relativedelta

import httpx
import pandas as pd
from dotenv import load_dotenv

load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger(__name__)

# ── Supabase ───────────────────────────────────────────────────────────────────
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")

_sb = None


def get_writer():
    global _sb
    if _sb is None:
        from supabase import create_client
        if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
            raise RuntimeError("SUPABASE_URL and SUPABASE_SERVICE_KEY required")
        _sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)
    return _sb


# ── NPP Monthly XLS ────────────────────────────────────────────────────────────
# URL pattern verified against NPP portal as of May 2026.
# Files may occasionally move — failures are logged and skipped gracefully.
NPP_URL_PATTERN = (
    "https://npp.gov.in/public-reports/cea/monthly/generation/"
    "18_col_act/{year}/{month:02d}/18_col_act-16_{year}-{month:02d}.xls"
)

# Column names in the NPP XLS (may vary slightly by year — we use positional fallback)
NPP_PLANT_COL    = "POWER STATION"
NPP_STATE_COL    = "STATE"
NPP_CAPACITY_COL = "INSTALLED CAPACITY (MW)"
NPP_ACTUAL_COL   = "ACTUAL GENERATION (MU)"
NPP_PROG_COL     = "PROGRAMME (MU)"
NPP_FUEL_TYPES   = {"SOLAR", "WIND", "SMALL HYDRO", "BIOMASS", "BAGASSE", "RES"}


def _parse_npp_xls(raw_bytes: bytes, year: int, month: int) -> list[dict]:
    """Parse NPP XLS bytes into records for generation_timeseries."""
    records = []
    try:
        df = pd.read_excel(io.BytesIO(raw_bytes), engine="xlrd", header=None)
    except Exception as e:
        logger.warning(f"  NPP {year}-{month:02d}: Excel parse failed — {e}")
        return []

    # Find the header row (contains "POWER STATION" or "STATE")
    header_row = None
    for i, row in df.iterrows():
        row_vals = [str(v).upper().strip() for v in row.values]
        if any("POWER STATION" in v or "STATE" in v for v in row_vals):
            header_row = i
            break

    if header_row is None:
        logger.warning(f"  NPP {year}-{month:02d}: header row not found, skipping")
        return []

    df.columns = [str(v).strip().upper() for v in df.iloc[header_row].values]
    df = df.iloc[header_row + 1 :].reset_index(drop=True)

    # Identify columns (positional fallback if exact name not found)
    plant_col = NPP_PLANT_COL if NPP_PLANT_COL in df.columns else df.columns[1]
    state_col = NPP_STATE_COL if NPP_STATE_COL in df.columns else df.columns[2]

    actual_col = next(
        (c for c in df.columns if "ACTUAL" in c and ("GEN" in c or "MU" in c)), None
    )
    prog_col = next(
        (c for c in df.columns if "PROGRAMME" in c or "PROGRAMM" in c), None
    )
    capacity_col = next(
        (c for c in df.columns if "INSTALL" in c or "CAPACITY" in c), None
    )

    for _, row in df.iterrows():
        plant_name = str(row.get(plant_col, "")).strip()
        if not plant_name or plant_name.upper() in ("NAN", "TOTAL", ""):
            continue

        actual_mwh = None
        prog_mwh   = None
        capacity   = None

        try:
            if actual_col:
                v = float(row.get(actual_col, ""))
                actual_mwh = v * 1000 if v > 0 else None  # MU → MWh
        except (ValueError, TypeError):
            pass
        try:
            if prog_col:
                v = float(row.get(prog_col, ""))
                prog_mwh = v * 1000 if v > 0 else None
        except (ValueError, TypeError):
            pass
        try:
            if capacity_col:
                capacity = float(row.get(capacity_col, ""))
        except (ValueError, TypeError):
            pass

        records.append({
            "plant_name":    plant_name,
            "state":         str(row.get(state_col, "")).strip() or None,
            "year":          year,
            "month":         month,
            "actual_mwh":    actual_mwh,
            "programmed_mwh": prog_mwh,
            "source":        "NPP",
        })

    return records


def download_npp_monthly(year: int, month: int) -> list[dict] | None:
    """Download one month's NPP XLS. Returns list of records or None on failure."""
    url = NPP_URL_PATTERN.format(year=year, month=month)
    try:
        with httpx.Client(timeout=30, follow_redirects=True, verify=False) as client:
            resp = client.get(url)
            resp.raise_for_status()
        records = _parse_npp_xls(resp.content, year, month)
        logger.info(f"  NPP {year}-{month:02d}: {len(records)} records parsed")
        return records
    except httpx.HTTPStatusError as e:
        logger.warning(f"  NPP {year}-{month:02d}: HTTP {e.response.status_code} — skipping")
        return None
    except Exception as e:
        logger.warning(f"  NPP {year}-{month:02d}: {e} — skipping")
        return None


def upsert_timeseries(records: list[dict]) -> int:
    """Upsert records into generation_timeseries. Returns count inserted."""
    if not records:
        return 0
    sb = get_writer()
    chunk_size = 500
    total = 0
    for i in range(0, len(records), chunk_size):
        chunk = records[i : i + chunk_size]
        sb.table("generation_timeseries").upsert(
            chunk, on_conflict="plant_name,year,month,source"
        ).execute()
        total += len(chunk)
    return total


# ── MERIT India — STUB ─────────────────────────────────────────────────────────
def download_merit_data() -> None:
    """
    MERIT India API is not publicly documented.
    To implement: open merit.new in a browser, open DevTools → Network tab,
    navigate to a plant page, copy the XHR request URL + headers, then
    replicate that request here with httpx.
    Until then this is a no-op stub.
    """
    logger.info("MERIT India: stub — requires browser DevTools reverse engineering")


# ── CEA Daily — STUB ──────────────────────────────────────────────────────────
def download_cea_daily(target_date: date) -> list[dict] | None:
    """
    CEA daily state-level generation aggregate.
    Endpoint structure is not confirmed — fails gracefully.
    """
    url = f"https://cea.nic.in/api/daily_generation/{target_date.isoformat()}"
    try:
        with httpx.Client(timeout=15, follow_redirects=True, verify=False) as client:
            resp = client.get(url)
            resp.raise_for_status()
            return resp.json()
    except Exception as e:
        logger.debug(f"CEA daily {target_date}: {e}")
        return None


# ── Main sync loop ─────────────────────────────────────────────────────────────
def download_npp_monthly_sync(from_year: int = 2018, to_year: int | None = None) -> None:
    """
    Loop Jan {from_year} → current month, download NPP XLS, upsert to Supabase.
    Designed to be called from APScheduler (monthly) or standalone.
    """
    today = date.today()
    to_year = to_year or today.year
    current = date(from_year, 1, 1)
    end     = date(today.year, today.month, 1)

    total_records = 0
    months_ok = 0
    months_skipped = 0

    logger.info(f"NPP sync: {from_year}-01 → {today.year}-{today.month:02d}")

    while current <= end:
        records = download_npp_monthly(current.year, current.month)
        if records:
            inserted = upsert_timeseries(records)
            total_records += inserted
            months_ok += 1
        else:
            months_skipped += 1
        current += relativedelta(months=1)

    logger.info(
        f"NPP sync complete: {months_ok} months OK, {months_skipped} skipped, "
        f"{total_records} total records upserted"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect generation timeseries data")
    parser.add_argument("--from-year", type=int, default=2018)
    parser.add_argument("--to-year",   type=int, default=None)
    args = parser.parse_args()

    print(f"\n{'='*60}")
    print(f"  EnergyGuard — Generation Data Collection")
    print(f"{'='*60}\n")

    download_npp_monthly_sync(from_year=args.from_year, to_year=args.to_year)
    download_merit_data()

    print(f"\n{'='*60}")
    print(f"  ✅  Data collection complete")
    print(f"{'='*60}\n")
