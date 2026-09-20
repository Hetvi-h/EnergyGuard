#!/usr/bin/env python3
"""
generate_mock_lstm_data.py — Generate realistic daily generation data for 32 plants.

Calibration source (real datasets):
  - Solar: anikannal Kaggle dataset, Plant_1_Generation_Data.csv
    (Plant 4135001, 22 inverters, 15-min intervals, 34 days, May-Jun 2020)
    ⚠ Single reference plant, not fleet-averaged.
  - Wind: T1.csv (SCADA turbine, ~3.6 MW rated, 10-min intervals, Jan-Dec 2018)
    ⚠ Single reference turbine, not fleet-averaged.
  - Hydro: Physics-reasoned (no real Indian sub-daily hydro dataset available).
  - Biomass: Physics-reasoned (no real Indian biomass generation dataset available).

Output:
  - data/raw/cea_daily_generation_2019_2026.csv
  - data/anomaly_ground_truth.json

Usage (run from project root):
    python backend/scripts/generate_mock_lstm_data.py
"""

import os
import json
import logging
import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Dict, List, Tuple, Optional

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

# ─── Real-Data Calibration Constants ──────────────────────────────────────────
# Derived from actual datasets; see calibration_report.py for methodology.


@dataclass(frozen=True)
class SolarCalibration:
    """From anikannal Plant_1_Generation_Data.csv (single plant, 34 days)."""
    cv_pct: float = 13.7           # Coefficient of variation (std/mean %)
    ar1_coefficient: float = 0.318  # AR(1) autocorrelation coefficient
    ar1_residual_cv: float = 13.0   # Residual CV after AR(1) fit (%)
    p5_pct_of_mean: float = 80.0    # 5th percentile as % of mean
    p95_pct_of_mean: float = 119.0  # 95th percentile as % of mean
    cuf_range: Tuple[float, float] = (0.18, 0.22)  # Capacity Utilization Factor
    degradation_pct_per_year: float = 0.5
    # Seasonal shape: peak Apr-Jun, trough Dec-Jan
    seasonal_peak_months: Tuple[int, ...] = (4, 5, 6)
    seasonal_trough_months: Tuple[int, ...] = (12, 1)


@dataclass(frozen=True)
class WindCalibration:
    """From T1.csv SCADA data (single turbine, 351 valid days, full year 2018)."""
    cv_pct: float = 81.1           # Coefficient of variation (std/mean %)
    ar1_coefficient: float = 0.534  # AR(1) autocorrelation coefficient
    ar1_residual_cv: float = 68.7   # Residual CV after AR(1) fit (%)
    near_zero_pct: float = 13.0     # % of days with <10% of mean output
    p5_pct_of_mean: float = 2.0
    p95_pct_of_mean: float = 254.0
    cuf_range: Tuple[float, float] = (0.25, 0.35)
    # Monthly CUF pattern from real data (not Indian monsoon — this is European wind)
    # For Indian wind, we impose a monsoon-peaking seasonal curve instead.
    monthly_cuf_real: Dict[int, float] = field(default_factory=lambda: {
        1: 37.2, 2: 41.8, 3: 54.2, 4: 22.8, 5: 23.2, 6: 27.2,
        7: 13.3, 8: 54.5, 9: 39.4, 10: 39.5, 11: 52.9, 12: 32.6
    })


@dataclass(frozen=True)
class HydroCalibration:
    """Physics-reasoned. NO real-data calibration available for Indian hydro."""
    cv_pct: float = 25.0
    ar1_coefficient: float = 0.6
    ar1_residual_cv: float = 20.0
    cuf_range: Tuple[float, float] = (0.35, 0.45)
    maintenance_prob_per_day: float = 0.005  # ~1.8 events/year
    maintenance_duration_days: Tuple[int, int] = (3, 10)


@dataclass(frozen=True)
class BiomassCalibration:
    """Physics-reasoned. NO real-data calibration available for Indian biomass."""
    cv_pct: float = 8.0
    ar1_coefficient: float = 0.3
    ar1_residual_cv: float = 7.0
    cuf_range: Tuple[float, float] = (0.60, 0.70)
    outage_prob_per_day: float = 0.003  # ~1.1 events/year
    outage_duration_days: Tuple[int, int] = (3, 14)


SOLAR_CAL = SolarCalibration()
WIND_CAL = WindCalibration()
HYDRO_CAL = HydroCalibration()
BIOMASS_CAL = BiomassCalibration()


# ─── 32 Plants (verified against plant_master_registry.csv) ───────────────────

PLANT_IDS = {
    "Solar": [
        "EG_00001", "EG_00002", "EG_00016", "EG_00028", "EG_00034",
        "EG_00037", "EG_00050", "EG_00100", "EG_00200", "EG_00500",
    ],
    "Wind": [
        "EG_03421", "EG_03422", "EG_03425", "EG_03430", "EG_03435",
        "EG_03440", "EG_03450", "EG_03460", "EG_03470", "EG_03480",
    ],
    "Hydro": [
        "EG_03711", "EG_03712", "EG_03715", "EG_03720", "EG_03725", "EG_03730",
    ],
    "Biomass": [
        "EG_03915", "EG_03916", "EG_03917", "EG_03920", "EG_03921", "EG_03922",
    ],
}


# ─── Seasonal Curve Functions ─────────────────────────────────────────────────

def solar_seasonal_factor(day_of_year: int) -> float:
    """Peak Apr-Jun (days 91-181), trough Dec-Jan (days 335-31).
    Returns multiplier centered around 1.0, range ~0.75 to ~1.25."""
    # Primary annual cycle: peak near day 135 (mid-May)
    primary = 0.15 * np.cos(2 * np.pi * (day_of_year - 135) / 365)
    # Secondary harmonic for sharper trough in Dec-Jan
    secondary = 0.05 * np.cos(4 * np.pi * (day_of_year - 135) / 365)
    return 1.0 + primary + secondary


def wind_seasonal_factor(day_of_year: int) -> float:
    """Indian wind: peak Jun-Sep (monsoon), trough Feb-Apr.
    Returns multiplier centered around 1.0, range ~0.5 to ~1.6."""
    # Peak near day 210 (late July, monsoon peak)
    primary = 0.35 * np.cos(2 * np.pi * (day_of_year - 210) / 365)
    secondary = 0.10 * np.cos(4 * np.pi * (day_of_year - 210) / 365)
    return 1.0 + primary + secondary


def hydro_seasonal_factor(day_of_year: int) -> float:
    """Monsoon peak Jun-Sep + snowmelt peak Mar-May, winter trough.
    Returns multiplier centered around 1.0, range ~0.6 to ~1.4."""
    # Monsoon component (peak day 210)
    monsoon = 0.25 * np.cos(2 * np.pi * (day_of_year - 210) / 365)
    # Snowmelt component (peak day 120, April)
    snowmelt = 0.10 * np.cos(2 * np.pi * (day_of_year - 120) / 365)
    return 1.0 + monsoon + snowmelt


# ─── Generation Functions ─────────────────────────────────────────────────────

def generate_solar_daily(
    capacity_mw: float,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
    commissioning_year: int = 2015,
) -> np.ndarray:
    """Generate daily solar generation using AR(1) model calibrated from real data."""
    n = len(dates)
    cuf_base = rng.uniform(*SOLAR_CAL.cuf_range)
    max_daily_mwh = capacity_mw * 24  # theoretical max
    mean_daily = max_daily_mwh * cuf_base

    # Noise parameters from real calibration
    ar1 = SOLAR_CAL.ar1_coefficient
    residual_std = mean_daily * (SOLAR_CAL.ar1_residual_cv / 100.0)

    gen = np.zeros(n)
    # Initialize first day
    gen[0] = mean_daily * solar_seasonal_factor(dates[0].day_of_year)

    for i in range(1, n):
        doy = dates[i].day_of_year
        seasonal = mean_daily * solar_seasonal_factor(doy)

        # Degradation: -0.5%/year from commissioning
        years_since = (dates[i].year - commissioning_year) + dates[i].day_of_year / 365.0
        degradation = max(0.7, 1.0 - SOLAR_CAL.degradation_pct_per_year / 100.0 * years_since)

        # AR(1): today = ar1 * (yesterday - seasonal_yesterday) + seasonal_today + noise
        prev_seasonal = mean_daily * solar_seasonal_factor(dates[i - 1].day_of_year)
        innovation = rng.normal(0, residual_std)
        deviation = ar1 * (gen[i - 1] - prev_seasonal * degradation) + innovation
        gen[i] = max(0, seasonal * degradation + deviation)

        # Occasional cloud dips (from real P5 = 80% of mean)
        if rng.random() < 0.03:  # ~11 days/year with significant cloud cover
            gen[i] *= rng.uniform(0.5, 0.8)

    return gen


def generate_wind_daily(
    capacity_mw: float,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate daily wind generation using AR(1) model calibrated from real data."""
    n = len(dates)
    cuf_base = rng.uniform(*WIND_CAL.cuf_range)
    max_daily_mwh = capacity_mw * 24
    mean_daily = max_daily_mwh * cuf_base

    ar1 = WIND_CAL.ar1_coefficient
    residual_std = mean_daily * (WIND_CAL.ar1_residual_cv / 100.0)

    gen = np.zeros(n)
    gen[0] = mean_daily * wind_seasonal_factor(dates[0].day_of_year)

    for i in range(1, n):
        doy = dates[i].day_of_year
        seasonal = mean_daily * wind_seasonal_factor(doy)

        prev_seasonal = mean_daily * wind_seasonal_factor(dates[i - 1].day_of_year)
        innovation = rng.normal(0, residual_std)
        deviation = ar1 * (gen[i - 1] - prev_seasonal) + innovation

        val = seasonal + deviation

        # Near-zero days: 13% of days in real data have <10% output
        if rng.random() < 0.02:  # Extra near-zero events beyond what AR(1) produces
            val = mean_daily * rng.uniform(0.0, 0.05)

        gen[i] = max(0, val)

    return gen


def generate_hydro_daily(
    capacity_mw: float,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate daily hydro generation. Physics-reasoned — no real-data calibration."""
    n = len(dates)
    cuf_base = rng.uniform(*HYDRO_CAL.cuf_range)
    max_daily_mwh = capacity_mw * 24
    mean_daily = max_daily_mwh * cuf_base

    ar1 = HYDRO_CAL.ar1_coefficient
    residual_std = mean_daily * (HYDRO_CAL.ar1_residual_cv / 100.0)

    gen = np.zeros(n)
    gen[0] = mean_daily * hydro_seasonal_factor(dates[0].day_of_year)

    # Pre-compute maintenance windows
    maintenance_starts = []
    i = 0
    while i < n:
        if rng.random() < HYDRO_CAL.maintenance_prob_per_day:
            duration = rng.integers(*HYDRO_CAL.maintenance_duration_days)
            maintenance_starts.append((i, i + duration))
            i += duration
        else:
            i += 1

    in_maintenance = np.zeros(n, dtype=bool)
    for start, end in maintenance_starts:
        in_maintenance[start:min(end, n)] = True

    for i in range(1, n):
        if in_maintenance[i]:
            gen[i] = mean_daily * rng.uniform(0.0, 0.05)  # Near-zero during maintenance
            continue

        doy = dates[i].day_of_year
        seasonal = mean_daily * hydro_seasonal_factor(doy)
        prev_seasonal = mean_daily * hydro_seasonal_factor(dates[i - 1].day_of_year)
        innovation = rng.normal(0, residual_std)
        deviation = ar1 * (gen[i - 1] - prev_seasonal) + innovation
        gen[i] = max(0, seasonal + deviation)

    return gen


def generate_biomass_daily(
    capacity_mw: float,
    dates: pd.DatetimeIndex,
    rng: np.random.Generator,
) -> np.ndarray:
    """Generate daily biomass generation. Physics-reasoned — no real-data calibration."""
    n = len(dates)
    cuf_base = rng.uniform(*BIOMASS_CAL.cuf_range)
    max_daily_mwh = capacity_mw * 24
    mean_daily = max_daily_mwh * cuf_base

    ar1 = BIOMASS_CAL.ar1_coefficient
    residual_std = mean_daily * (BIOMASS_CAL.ar1_residual_cv / 100.0)

    gen = np.zeros(n)
    gen[0] = mean_daily

    # Pre-compute outage windows
    outage_starts = []
    i = 0
    while i < n:
        if rng.random() < BIOMASS_CAL.outage_prob_per_day:
            duration = rng.integers(*BIOMASS_CAL.outage_duration_days)
            outage_starts.append((i, i + duration))
            i += duration
        else:
            i += 1

    in_outage = np.zeros(n, dtype=bool)
    for start, end in outage_starts:
        in_outage[start:min(end, n)] = True

    for i in range(1, n):
        if in_outage[i]:
            gen[i] = 0.0
            continue

        # Biomass is flat baseload — very mild seasonal variation
        # Slight dip in monsoon (wet biomass fuel)
        doy = dates[i].day_of_year
        seasonal = 1.0 - 0.05 * np.cos(2 * np.pi * (doy - 210) / 365)
        target = mean_daily * seasonal

        innovation = rng.normal(0, residual_std)
        deviation = ar1 * (gen[i - 1] - mean_daily) + innovation
        gen[i] = max(0, target + deviation)

    return gen


# ─── Anomaly Injection ────────────────────────────────────────────────────────

@dataclass
class AnomalySpec:
    plant_id: str
    anomaly_type: str  # "dsm_smoothing", "step_jump", "impossible_consistency", "hard_negative"
    start_date: str
    end_date: str
    description: str


def define_anomalies() -> List[AnomalySpec]:
    """Define the 8 anomaly injections (2 per fuel type)."""
    return [
        # DSM smoothing — 2 plants
        AnomalySpec("EG_00002", "dsm_smoothing", "2024-03-01", "2024-05-15",
                     "Solar: variance drops to ~1.4% CV (vs normal ~13.7%)"),
        AnomalySpec("EG_03422", "dsm_smoothing", "2024-04-01", "2024-06-15",
                     "Wind: variance drops to ~8% CV (vs normal ~81%)"),
        # Step-jump — 2 plants
        AnomalySpec("EG_00034", "step_jump", "2024-06-01", "2024-08-15",
                     "Solar: output jumps +50% above seasonal baseline"),
        AnomalySpec("EG_03435", "step_jump", "2024-05-01", "2024-07-15",
                     "Wind: output jumps +45% above seasonal baseline"),
        # Impossible consistency — 2 plants
        AnomalySpec("EG_03720", "impossible_consistency", "2024-07-01", "2024-09-01",
                     "Hydro: identical output for 5-7 consecutive days, repeating"),
        AnomalySpec("EG_03920", "impossible_consistency", "2024-04-01", "2024-06-01",
                     "Biomass: identical output for 5-7 consecutive days, repeating"),
        # Hard negative (should NOT be flagged) — 2 plants
        AnomalySpec("EG_03725", "hard_negative", "2024-08-01", "2024-08-14",
                     "Hydro: legitimate maintenance gap — should NOT be flagged"),
        AnomalySpec("EG_03921", "hard_negative", "2024-05-01", "2024-05-14",
                     "Biomass: legitimate fuel supply interruption — should NOT be flagged"),
    ]


def inject_anomaly(gen: np.ndarray, dates: pd.DatetimeIndex, spec: AnomalySpec,
                    rng: np.random.Generator) -> np.ndarray:
    """Inject a specific anomaly into the generation array."""
    gen = gen.copy()
    start = pd.Timestamp(spec.start_date)
    end = pd.Timestamp(spec.end_date)
    mask = (dates >= start) & (dates <= end)
    idx = np.where(mask)[0]

    if len(idx) == 0:
        logger.warning(f"No dates in range {spec.start_date} to {spec.end_date} for {spec.plant_id}")
        return gen

    if spec.anomaly_type == "dsm_smoothing":
        # Replace with near-constant output (very low variance)
        window_mean = gen[idx].mean()
        # Variance drops to ~10% of normal
        smoothed_noise_std = window_mean * 0.01  # ~1% CV
        gen[idx] = window_mean + rng.normal(0, smoothed_noise_std, len(idx))
        gen[idx] = np.maximum(gen[idx], 0)

    elif spec.anomaly_type == "step_jump":
        # Output jumps 40-60% above seasonal baseline
        jump_factor = rng.uniform(1.40, 1.60)
        gen[idx] = gen[idx] * jump_factor

    elif spec.anomaly_type == "impossible_consistency":
        # Identical output for 5-7 consecutive days, repeating through window
        i = 0
        while i < len(idx):
            run_length = rng.integers(5, 8)  # 5-7 identical days
            fixed_val = gen[idx[i]]  # Lock to first day's value in the run
            end_run = min(i + run_length, len(idx))
            gen[idx[i:end_run]] = fixed_val
            # Skip a day or two between runs for slight variety
            i = end_run + rng.integers(1, 3)

    elif spec.anomaly_type == "hard_negative":
        # Legitimate maintenance gap — zero output
        gen[idx] = 0.0
        # Gradual ramp-back in last 2 days
        if len(idx) >= 3:
            gen[idx[-2]] = gen[max(0, idx[0] - 1)] * 0.3
            gen[idx[-1]] = gen[max(0, idx[0] - 1)] * 0.7

    return gen


# ─── Main Pipeline ────────────────────────────────────────────────────────────

def load_registry() -> pd.DataFrame:
    """Load plant registry and extract metadata for the 32 selected plants."""
    registry_path = os.path.join("data", "plant_master_registry.csv")
    if not os.path.exists(registry_path):
        raise FileNotFoundError(f"Registry not found at {registry_path}")
    reg = pd.read_csv(registry_path)
    all_ids = []
    for ids in PLANT_IDS.values():
        all_ids.extend(ids)
    subset = reg[reg["plant_id"].isin(all_ids)].copy()

    # Verify all found
    found = set(subset["plant_id"])
    missing = set(all_ids) - found
    if missing:
        logger.error(f"Missing plant IDs in registry: {missing}")
        raise ValueError(f"Missing plant IDs: {missing}")

    logger.info(f"Loaded {len(subset)} plants from registry")
    return subset


def generate_all_plants() -> Tuple[pd.DataFrame, List[dict]]:
    """Generate daily data for all 32 plants, inject anomalies, return DataFrame + ground truth."""
    registry = load_registry()
    dates = pd.date_range("2019-01-01", "2026-07-01", freq="D")

    anomaly_specs = define_anomalies()
    anomaly_plant_ids = {s.plant_id for s in anomaly_specs}

    records = []
    ground_truth = []
    rng = np.random.default_rng(seed=42)

    for _, row in registry.iterrows():
        plant_id = row["plant_id"]
        plant_name = row["plant_name"]
        fuel_type = row["fuel_type"]
        capacity_mw = float(row["capacity_mw"])
        state = row["state"]
        commissioning_year = int(row["commissioning_year"]) if pd.notna(row.get("commissioning_year")) else 2015

        logger.info(f"Generating {fuel_type} plant {plant_id} ({plant_name}, {capacity_mw} MW)")

        # Generate base generation
        if fuel_type == "Solar":
            gen = generate_solar_daily(capacity_mw, dates, rng, commissioning_year)
        elif fuel_type == "Wind":
            gen = generate_wind_daily(capacity_mw, dates, rng)
        elif fuel_type == "Hydro":
            gen = generate_hydro_daily(capacity_mw, dates, rng)
        elif fuel_type == "Biomass":
            gen = generate_biomass_daily(capacity_mw, dates, rng)
        else:
            logger.warning(f"Unknown fuel type {fuel_type} for {plant_id}, using biomass model")
            gen = generate_biomass_daily(capacity_mw, dates, rng)

        # Inject anomaly if applicable
        matching_specs = [s for s in anomaly_specs if s.plant_id == plant_id]
        for spec in matching_specs:
            logger.info(f"  Injecting anomaly: {spec.anomaly_type} ({spec.start_date} to {spec.end_date})")
            gen = inject_anomaly(gen, dates, spec, rng)
            ground_truth.append({
                "plant_id": plant_id,
                "plant_name": plant_name,
                "fuel_type": fuel_type,
                "anomaly_type": spec.anomaly_type,
                "start_date": spec.start_date,
                "end_date": spec.end_date,
                "description": spec.description,
                "should_flag": spec.anomaly_type != "hard_negative",
            })

        # Build records
        for i, d in enumerate(dates):
            records.append({
                "date": d.strftime("%Y-%m-%d"),
                "plant_id": plant_id,
                "plant_name": plant_name,
                "fuel_type": fuel_type,
                "capacity_mw": capacity_mw,
                "state": state if pd.notna(state) else "",
                "actual_generation": round(gen[i], 2),
            })

    df = pd.DataFrame(records)
    return df, ground_truth


def run_sanity_checks(df: pd.DataFrame, ground_truth: List[dict]) -> bool:
    """Run automated sanity checks on generated data. Returns True if all pass."""
    all_pass = True

    # Check 1: All 32 plant_ids present
    expected_ids = set()
    for ids in PLANT_IDS.values():
        expected_ids.update(ids)
    actual_ids = set(df["plant_id"].unique())
    if expected_ids != actual_ids:
        logger.error(f"FAIL: Plant ID mismatch. Missing: {expected_ids - actual_ids}, Extra: {actual_ids - expected_ids}")
        all_pass = False
    else:
        logger.info(f"PASS: All 32 plant IDs present")

    # Check 2: No NaN values in actual_generation
    nan_count = df["actual_generation"].isna().sum()
    if nan_count > 0:
        logger.error(f"FAIL: {nan_count} NaN values in actual_generation")
        all_pass = False
    else:
        logger.info(f"PASS: No NaN values")

    # Check 3: Date range
    dates = pd.to_datetime(df["date"])
    if dates.min() != pd.Timestamp("2019-01-01") or dates.max() != pd.Timestamp("2026-07-01"):
        logger.error(f"FAIL: Date range {dates.min()} to {dates.max()}, expected 2019-01-01 to 2026-07-01")
        all_pass = False
    else:
        logger.info(f"PASS: Date range 2019-01-01 to 2026-07-01")

    # Check 4: CUF ranges by fuel type (exclude anomaly windows)
    anomaly_pids = {gt["plant_id"] for gt in ground_truth if gt["should_flag"]}
    for fuel_type, expected_cuf_lo, expected_cuf_hi in [
        ("Solar", 0.10, 0.30), ("Wind", 0.15, 0.50),
        ("Hydro", 0.25, 0.55), ("Biomass", 0.45, 0.80),
    ]:
        sub = df[(df["fuel_type"] == fuel_type) & (~df["plant_id"].isin(anomaly_pids))]
        if len(sub) == 0:
            continue
        # Compute CUF: actual_generation(MWh) / (capacity_MW * 24h)
        sub = sub.copy()
        sub["cuf"] = sub["actual_generation"] / (sub["capacity_mw"] * 24)
        median_cuf = sub["cuf"].median()
        if expected_cuf_lo <= median_cuf <= expected_cuf_hi:
            logger.info(f"PASS: {fuel_type} median CUF = {median_cuf:.3f} (expected {expected_cuf_lo}-{expected_cuf_hi})")
        else:
            logger.warning(f"WARN: {fuel_type} median CUF = {median_cuf:.3f} (expected {expected_cuf_lo}-{expected_cuf_hi})")

    # Check 5: Variance check for clean solar plants
    clean_solar = [pid for pid in PLANT_IDS["Solar"] if pid not in anomaly_pids]
    for pid in clean_solar[:3]:  # spot-check 3
        sub = df[df["plant_id"] == pid]["actual_generation"]
        cv = sub.std() / sub.mean() * 100
        if 8 < cv < 25:
            logger.info(f"PASS: {pid} Solar CV = {cv:.1f}% (expected 8-25%)")
        else:
            logger.warning(f"WARN: {pid} Solar CV = {cv:.1f}% (expected 8-25%)")

    # Check 6: Variance check for clean wind plants
    clean_wind = [pid for pid in PLANT_IDS["Wind"] if pid not in anomaly_pids]
    for pid in clean_wind[:3]:
        sub = df[df["plant_id"] == pid]["actual_generation"]
        cv = sub.std() / sub.mean() * 100
        if 50 < cv < 120:
            logger.info(f"PASS: {pid} Wind CV = {cv:.1f}% (expected 50-120%)")
        else:
            logger.warning(f"WARN: {pid} Wind CV = {cv:.1f}% (expected 50-120%)")

    # Check 7: No negative values
    neg_count = (df["actual_generation"] < 0).sum()
    if neg_count > 0:
        logger.error(f"FAIL: {neg_count} negative generation values")
        all_pass = False
    else:
        logger.info(f"PASS: No negative values")

    return all_pass


def main():
    logger.info("=" * 60)
    logger.info("  EnergyGuard — Calibrated Mock Data Generation")
    logger.info("=" * 60)

    # Generate
    df, ground_truth = generate_all_plants()

    # Save CSV
    os.makedirs("data/raw", exist_ok=True)
    csv_path = os.path.join("data", "raw", "cea_daily_generation_2019_2026.csv")
    df.to_csv(csv_path, index=False)
    logger.info(f"Saved {len(df):,} rows to {csv_path}")

    # Save ground truth
    gt_path = os.path.join("data", "anomaly_ground_truth.json")
    with open(gt_path, "w") as f:
        json.dump(ground_truth, f, indent=2)
    logger.info(f"Saved {len(ground_truth)} anomaly specs to {gt_path}")

    # Sanity checks
    logger.info("\n" + "=" * 60)
    logger.info("  Running Sanity Checks")
    logger.info("=" * 60)
    ok = run_sanity_checks(df, ground_truth)

    if ok:
        logger.info("\n✅ All sanity checks passed")
    else:
        logger.warning("\n⚠️  Some sanity checks failed — review output above")

    # Summary stats
    logger.info("\n" + "=" * 60)
    logger.info("  Summary Statistics")
    logger.info("=" * 60)
    for ft in ["Solar", "Wind", "Hydro", "Biomass"]:
        sub = df[df["fuel_type"] == ft]
        n_plants = sub["plant_id"].nunique()
        mean_gen = sub["actual_generation"].mean()
        logger.info(f"  {ft}: {n_plants} plants, mean daily gen = {mean_gen:,.1f} MWh")


if __name__ == "__main__":
    main()
