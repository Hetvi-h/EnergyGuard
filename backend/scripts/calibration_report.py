#!/usr/bin/env python3
"""
calibration_report.py — Derive and report real-data calibration statistics.

Computes variance, autocorrelation, and seasonal patterns from actual
solar and wind datasets, producing the calibration numbers used in
generate_mock_lstm_data.py.

⚠ KNOWN LIMITATION: Calibration statistics are derived from a SINGLE
reference dataset per fuel type, not fleet-wide averages:
  - Solar: anikannal Kaggle dataset, Plant 4135001 (one Indian solar
    plant, 22 inverters, 34 days May-Jun 2020). This is one plant in
    one region during one season. Fleet-wide variance may differ.
  - Wind: T1.csv SCADA data (one turbine, ~3.6 MW, Jan-Dec 2018).
    This is a single turbine at a single site. Indian wind farms have
    different geography and monsoon patterns.
  - Hydro: No real-data calibration. Physics-reasoned estimates.
  - Biomass: No real-data calibration. Physics-reasoned estimates.

To improve calibration fidelity, add more reference datasets per fuel
type and compute fleet-averaged statistics.

Usage (run from project root):
    python backend/scripts/calibration_report.py
"""

import os
import logging
import numpy as np
import pandas as pd

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


def analyze_solar(data_dir: str) -> dict:
    """Analyze real solar data and return calibration statistics."""
    path = os.path.join(data_dir, "Plant_1_Generation_Data.csv")
    if not os.path.exists(path):
        logger.warning(f"Solar data not found at {path}")
        return {}

    solar = pd.read_csv(path)
    solar["DATE_TIME"] = pd.to_datetime(solar["DATE_TIME"], format="%d-%m-%Y %H:%M")
    solar["date"] = solar["DATE_TIME"].dt.date

    # Aggregate: max DAILY_YIELD per inverter per day, then sum
    daily_inv = solar.groupby(["PLANT_ID", "date", "SOURCE_KEY"])["DAILY_YIELD"].max().reset_index()
    daily_plant = daily_inv.groupby(["PLANT_ID", "date"])["DAILY_YIELD"].sum().reset_index()
    daily_plant = daily_plant.sort_values("date")

    vals = daily_plant["DAILY_YIELD"].values
    mean_gen = vals.mean()
    std_gen = vals.std()

    # AR(1) fit
    x, y = vals[:-1], vals[1:]
    ar1_coeff = np.corrcoef(x, y)[0, 1]
    residuals = y - (np.polyfit(x, y, 1)[1] + np.polyfit(x, y, 1)[0] * x)
    residual_cv = residuals.std() / mean_gen * 100

    # Percentiles
    percentiles = {f"p{p}": float(np.percentile(vals, p)) for p in [5, 10, 25, 50, 75, 90, 95]}

    return {
        "source_file": "Plant_1_Generation_Data.csv",
        "source_description": "Anikannal Kaggle dataset, Plant 4135001, 22 inverters",
        "limitation": "SINGLE PLANT — not a fleet average. One Indian solar plant, "
                      "one region (likely Karnataka/Telangana), 34 days May-Jun 2020.",
        "plant_id": int(daily_plant["PLANT_ID"].iloc[0]),
        "n_inverters": solar["SOURCE_KEY"].nunique(),
        "n_days": len(daily_plant),
        "date_range": f"{daily_plant['date'].min()} to {daily_plant['date'].max()}",
        "mean_daily_kwh": round(mean_gen, 1),
        "std_daily_kwh": round(std_gen, 1),
        "cv_pct": round(std_gen / mean_gen * 100, 1),
        "autocorrelation_lag1": round(float(pd.Series(vals).autocorr(lag=1)), 4),
        "autocorrelation_lag2": round(float(pd.Series(vals).autocorr(lag=2)), 4),
        "ar1_coefficient": round(ar1_coeff, 4),
        "ar1_residual_cv_pct": round(residual_cv, 1),
        "percentiles": percentiles,
        "mean_abs_day_change_pct": round(np.abs(np.diff(vals)).mean() / mean_gen * 100, 1),
    }


def analyze_wind(data_dir: str) -> dict:
    """Analyze real wind data and return calibration statistics."""
    path = os.path.join(data_dir, "T1.csv")
    if not os.path.exists(path):
        logger.warning(f"Wind data not found at {path}")
        return {}

    wind = pd.read_csv(path)
    wind["datetime"] = pd.to_datetime(wind["Date/Time"], format="%d %m %Y %H:%M")
    wind["date"] = wind["datetime"].dt.date

    daily = wind.groupby("date")["LV ActivePower (kW)"].agg(["sum", "count"]).reset_index()
    daily.columns = ["date", "power_sum", "count"]
    daily["daily_kwh"] = daily["power_sum"] * (10.0 / 60.0)
    daily = daily[daily["count"] >= 100].sort_values("date")

    vals = daily["daily_kwh"].values
    mean_gen = vals.mean()
    std_gen = vals.std()

    # AR(1) fit
    x, y = vals[:-1], vals[1:]
    ar1_coeff = np.corrcoef(x, y)[0, 1]
    poly = np.polyfit(x, y, 1)
    residuals = y - (poly[1] + poly[0] * x)
    residual_cv = residuals.std() / mean_gen * 100

    # Percentiles
    percentiles = {f"p{p}": float(np.percentile(vals, p)) for p in [5, 10, 25, 50, 75, 90, 95]}

    # Monthly pattern
    daily["month"] = pd.to_datetime(daily["date"]).dt.month
    rated_kw = 3600
    monthly_cuf = {}
    for m, group in daily.groupby("month"):
        monthly_cuf[int(m)] = round(group["daily_kwh"].mean() / (rated_kw * 24) * 100, 1)

    return {
        "source_file": "T1.csv",
        "source_description": "SCADA wind turbine data, ~3.6 MW rated",
        "limitation": "SINGLE TURBINE — not a fleet average. One turbine at one site, "
                      "Jan-Dec 2018. Geography and wind patterns differ from Indian "
                      "monsoon-dominated wind farms.",
        "n_valid_days": len(daily),
        "date_range": f"{daily['date'].min()} to {daily['date'].max()}",
        "max_instantaneous_kw": round(wind["LV ActivePower (kW)"].max(), 1),
        "estimated_rated_kw": rated_kw,
        "mean_daily_kwh": round(mean_gen, 1),
        "std_daily_kwh": round(std_gen, 1),
        "cv_pct": round(std_gen / mean_gen * 100, 1),
        "autocorrelation_lag1": round(float(pd.Series(vals).autocorr(lag=1)), 4),
        "autocorrelation_lag7": round(float(pd.Series(vals).autocorr(lag=7)), 4),
        "ar1_coefficient": round(ar1_coeff, 4),
        "ar1_residual_cv_pct": round(residual_cv, 1),
        "near_zero_days_pct": round((vals < mean_gen * 0.1).sum() / len(vals) * 100, 1),
        "percentiles": percentiles,
        "monthly_cuf_pct": monthly_cuf,
        "mean_abs_day_change_pct": round(np.abs(np.diff(vals)).mean() / mean_gen * 100, 1),
    }


def print_report(solar_stats: dict, wind_stats: dict):
    """Print the calibration report."""
    print("\n" + "=" * 72)
    print("  ENERGYGUARD — Real-Data Calibration Report")
    print("=" * 72)

    print("\n⚠  IMPORTANT LIMITATION")
    print("-" * 72)
    print("  Solar and wind calibration statistics are each derived from a")
    print("  SINGLE reference plant/turbine, NOT a fleet average.")
    print("  This means the calibration captures the behavior of one specific")
    print("  installation and may not generalize to all plants of that type.")
    print("  To improve: add more reference datasets per fuel type.")
    print("\n⚠  THRESHOLD LIMITATION")
    print("-" * 72)
    print("  Per-fuel-type P95 reconstruction error thresholds are estimated from")
    print("  a small pool of clean plants (6-8 plants per fuel type).")
    print("  This sample size may be too small to fully capture fleet-wide variance.")

    if solar_stats:
        print("\n" + "=" * 72)
        print("  SOLAR CALIBRATION")
        print("=" * 72)
        print(f"  Source: {solar_stats['source_file']}")
        print(f"  Description: {solar_stats['source_description']}")
        print(f"  ⚠ {solar_stats['limitation']}")
        print(f"\n  Date range: {solar_stats['date_range']}")
        print(f"  Days analyzed: {solar_stats['n_days']}")
        print(f"  Inverters: {solar_stats['n_inverters']}")
        print(f"\n  {'Metric':<35} {'Value':>15}")
        print(f"  {'-'*35} {'-'*15}")
        print(f"  {'Mean daily output (kWh)':<35} {solar_stats['mean_daily_kwh']:>15,.1f}")
        print(f"  {'Std daily output (kWh)':<35} {solar_stats['std_daily_kwh']:>15,.1f}")
        print(f"  {'CV (std/mean)':<35} {solar_stats['cv_pct']:>14.1f}%")
        print(f"  {'Mean |day-to-day change|':<35} {solar_stats['mean_abs_day_change_pct']:>14.1f}%")
        print(f"  {'Autocorrelation lag-1':<35} {solar_stats['autocorrelation_lag1']:>15.4f}")
        print(f"  {'Autocorrelation lag-2':<35} {solar_stats['autocorrelation_lag2']:>15.4f}")
        print(f"  {'AR(1) coefficient':<35} {solar_stats['ar1_coefficient']:>15.4f}")
        print(f"  {'AR(1) residual CV':<35} {solar_stats['ar1_residual_cv_pct']:>14.1f}%")
        print(f"\n  Percentiles (daily kWh):")
        for k, v in solar_stats["percentiles"].items():
            pct_of_mean = v / solar_stats["mean_daily_kwh"] * 100
            print(f"    {k.upper()}: {v:>12,.1f} ({pct_of_mean:.0f}% of mean)")

    if wind_stats:
        print("\n" + "=" * 72)
        print("  WIND CALIBRATION")
        print("=" * 72)
        print(f"  Source: {wind_stats['source_file']}")
        print(f"  Description: {wind_stats['source_description']}")
        print(f"  ⚠ {wind_stats['limitation']}")
        print(f"\n  Date range: {wind_stats['date_range']}")
        print(f"  Valid days analyzed: {wind_stats['n_valid_days']}")
        print(f"  Max instantaneous power: {wind_stats['max_instantaneous_kw']:,.1f} kW")
        print(f"  Estimated rated capacity: {wind_stats['estimated_rated_kw']:,} kW")
        print(f"\n  {'Metric':<35} {'Value':>15}")
        print(f"  {'-'*35} {'-'*15}")
        print(f"  {'Mean daily output (kWh)':<35} {wind_stats['mean_daily_kwh']:>15,.1f}")
        print(f"  {'Std daily output (kWh)':<35} {wind_stats['std_daily_kwh']:>15,.1f}")
        print(f"  {'CV (std/mean)':<35} {wind_stats['cv_pct']:>14.1f}%")
        print(f"  {'Mean |day-to-day change|':<35} {wind_stats['mean_abs_day_change_pct']:>14.1f}%")
        print(f"  {'Autocorrelation lag-1':<35} {wind_stats['autocorrelation_lag1']:>15.4f}")
        print(f"  {'Autocorrelation lag-7':<35} {wind_stats['autocorrelation_lag7']:>15.4f}")
        print(f"  {'AR(1) coefficient':<35} {wind_stats['ar1_coefficient']:>15.4f}")
        print(f"  {'AR(1) residual CV':<35} {wind_stats['ar1_residual_cv_pct']:>14.1f}%")
        print(f"  {'Near-zero days (<10% mean)':<35} {wind_stats['near_zero_days_pct']:>14.1f}%")
        print(f"\n  Percentiles (daily kWh):")
        for k, v in wind_stats["percentiles"].items():
            pct_of_mean = v / wind_stats["mean_daily_kwh"] * 100
            print(f"    {k.upper()}: {v:>12,.1f} ({pct_of_mean:.0f}% of mean)")
        print(f"\n  Monthly CUF (%):")
        for m in sorted(wind_stats["monthly_cuf_pct"].keys()):
            v = wind_stats["monthly_cuf_pct"][m]
            bar = "█" * int(v / 2)
            print(f"    Month {m:2d}: {v:5.1f}%  {bar}")

    print("\n" + "=" * 72)
    print("  HYDRO — No real-data calibration")
    print("=" * 72)
    print("  No real Indian sub-daily hydro generation dataset was available.")
    print("  Calibration uses physics-reasoned estimates:")
    print("    CV: ~25% (smoother than wind, more variable than solar)")
    print("    AR(1): ~0.6 (moderate day-to-day persistence)")
    print("    CUF range: 35-45%")
    print("    Seasonal: monsoon peak Jun-Sep + snowmelt Mar-May, winter trough")
    print("    Maintenance: ~1.8 events/year, 3-10 days each")

    print("\n" + "=" * 72)
    print("  BIOMASS — No real-data calibration")
    print("=" * 72)
    print("  No real Indian biomass generation dataset was available.")
    print("  Calibration uses physics-reasoned estimates:")
    print("    CV: ~8% (flat baseload)")
    print("    AR(1): ~0.3 (low day-to-day persistence)")
    print("    CUF range: 60-70%")
    print("    Seasonal: slight monsoon dip (wet fuel)")
    print("    Outages: ~1.1 events/year, 3-14 days each (fuel supply)")

    print("\n" + "=" * 72)
    print("  CALIBRATION SUMMARY — Values Used in Synthetic Data Generator")
    print("=" * 72)
    print(f"\n  {'Fuel Type':<12} {'CV%':>8} {'AR(1)':>8} {'Residual CV%':>14} {'CUF Range':>12} {'Source':>20}")
    print(f"  {'-'*12} {'-'*8} {'-'*8} {'-'*14} {'-'*12} {'-'*20}")
    print(f"  {'Solar':<12} {'13.7':>8} {'0.318':>8} {'13.0':>14} {'18-22%':>12} {'1 plant (real)':>20}")
    print(f"  {'Wind':<12} {'81.1':>8} {'0.534':>8} {'68.7':>14} {'25-35%':>12} {'1 turbine (real)':>20}")
    print(f"  {'Hydro':<12} {'~25':>8} {'~0.6':>8} {'~20':>14} {'35-45%':>12} {'physics-reasoned':>20}")
    print(f"  {'Biomass':<12} {'~8':>8} {'~0.3':>8} {'~7':>14} {'60-70%':>12} {'physics-reasoned':>20}")
    print()


def main():
    data_dir = os.path.join("data", "raw")
    solar_stats = analyze_solar(data_dir)
    wind_stats = analyze_wind(data_dir)
    print_report(solar_stats, wind_stats)


if __name__ == "__main__":
    main()
