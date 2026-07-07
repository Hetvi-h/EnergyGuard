#!/usr/bin/env python3
"""
load_registry.py — Load plant_master_registry.csv and fraud_labels.csv into Supabase.

Usage (run from backend/ directory with venv activated):
    python scripts/load_registry.py

Env vars:
    SUPABASE_URL            — project URL
    SUPABASE_SERVICE_KEY    — service role key (NOT anon key) for RLS write access
    ENERGYGUARD_DATA_DIR    — path override (default: ../../data relative to backend/)
"""

import os, sys, math
import pandas as pd
from dotenv import load_dotenv
from supabase import create_client

# Load .env from backend/ directory
load_dotenv(dotenv_path=os.path.join(os.path.dirname(__file__), "..", ".env"))

# ── CSV paths ──────────────────────────────────────────────────────────────────
_script_dir = os.path.dirname(os.path.abspath(__file__))
CSV_DIR = os.getenv(
    "ENERGYGUARD_DATA_DIR",
    os.path.join(_script_dir, "..", "..", "data")
)
REGISTRY_CSV = os.path.join(CSV_DIR, "plant_master_registry.csv")
FRAUD_CSV    = os.path.join(CSV_DIR, "fraud_labels.csv")

if not os.path.exists(REGISTRY_CSV):
    raise FileNotFoundError(
        f"Registry CSV not found at {os.path.abspath(REGISTRY_CSV)}\n"
        f"Set ENERGYGUARD_DATA_DIR env var or place CSVs in EnergyGuard/data/"
    )
if not os.path.exists(FRAUD_CSV):
    raise FileNotFoundError(f"Fraud CSV not found at {os.path.abspath(FRAUD_CSV)}")

# ── Supabase (service role) ────────────────────────────────────────────────────
SUPABASE_URL = os.getenv("SUPABASE_URL")
SUPABASE_SERVICE_KEY = os.getenv("SUPABASE_SERVICE_KEY")

if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
    print("ERROR: SUPABASE_URL and SUPABASE_SERVICE_KEY must be set in backend/.env")
    sys.exit(1)

sb = create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)


# ── Helpers ────────────────────────────────────────────────────────────────────
def _to_none(val):
    """Convert NaN/NaT/empty string/pd.NA to None for JSON serialization."""
    if val is None or pd.isna(val):
        return None
    if isinstance(val, str) and val.strip() == "":
        return None
    # Convert numpy types to native Python types
    if hasattr(val, "item"):
        return val.item()
    return val


def clean(row: dict) -> dict:
    return {k: _to_none(v) for k, v in row.items()}


def upsert_chunks(table: str, records: list, chunk_size: int, conflict_col: str) -> int:
    total = 0
    for i in range(0, len(records), chunk_size):
        chunk = records[i : i + chunk_size]
        sb.table(table).upsert(chunk, on_conflict=conflict_col).execute()
        total += len(chunk)
        print(f"  [{table}] {total}/{len(records)} upserted …")
    return total


# ── Plant registry ─────────────────────────────────────────────────────────────
print(f"\n{'='*60}")
print(f"  Loading plant registry")
print(f"  Source: {os.path.abspath(REGISTRY_CSV)}")
print(f"{'='*60}")

df = pd.read_csv(REGISTRY_CSV)
print(f"  Read {len(df)} rows")

# Cast numeric columns
for col in ["capacity_mw", "latitude", "longitude"]:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce")

if "commissioning_year" in df.columns:
    df["commissioning_year"] = pd.to_numeric(df["commissioning_year"], errors="coerce")

# Drop rows with empty plant_id
df = df[df["plant_id"].notna() & (df["plant_id"].astype(str).str.strip() != "")]
print(f"  After filtering empty plant_ids: {len(df)} rows")

REGISTRY_COLS = [
    "plant_id", "plant_name", "fuel_type", "capacity_mw",
    "latitude", "longitude", "state", "district", "city",
    "owner", "operator", "commissioning_year", "status",
    "location_accuracy", "wiki_url", "data_source", "fraud_label",
]
use_cols = [c for c in REGISTRY_COLS if c in df.columns]
df = df[use_cols].copy()

# Safe int for commissioning_year
if "commissioning_year" in df.columns:
    df["commissioning_year"] = pd.to_numeric(df["commissioning_year"], errors="coerce").astype("Int64")

plant_records = [clean(r) for r in df.to_dict(orient="records")]
total_plants = upsert_chunks("plant_registry", plant_records, 500, "plant_id")
print(f"\n  ✅  {total_plants} plants upserted\n")


# ── Fraud cases ────────────────────────────────────────────────────────────────
print(f"{'='*60}")
print(f"  Loading fraud cases")
print(f"  Source: {os.path.abspath(FRAUD_CSV)}")
print(f"{'='*60}")

fdf = pd.read_csv(FRAUD_CSV)
print(f"  Read {len(fdf)} rows")

fdf = fdf[fdf["case_id"].notna() & (fdf["case_id"].astype(str).str.strip() != "")]
print(f"  After filtering empty case_ids: {len(fdf)} rows")

for col in ["penalty_amount_inr", "year"]:
    if col in fdf.columns:
        fdf[col] = pd.to_numeric(fdf[col], errors="coerce")

FRAUD_COLS = [
    "case_id", "company_name", "plant_name", "state", "technology",
    "fraud_type", "penalty_amount_inr", "penalty_desc", "year",
    "regulatory_body", "source", "description", "confidence", "data_source",
]
use_fraud_cols = [c for c in FRAUD_COLS if c in fdf.columns]
fdf = fdf[use_fraud_cols].copy()

for col in ["penalty_amount_inr", "year"]:
    if col in fdf.columns:
        fdf[col] = pd.to_numeric(fdf[col], errors="coerce").astype("Int64")

fraud_records = [clean(r) for r in fdf.to_dict(orient="records")]
total_cases = upsert_chunks("fraud_cases", fraud_records, 100, "case_id")
print(f"\n  ✅  {total_cases} cases upserted\n")


print(f"{'='*60}")
print(f"  🎉  Registry load complete!")
print(f"      {total_plants} plants  |  {total_cases} fraud cases")
print(f"{'='*60}\n")
