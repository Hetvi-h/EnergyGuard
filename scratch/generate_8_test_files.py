import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

OUT_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'test_samples')
os.makedirs(OUT_DIR, exist_ok=True)

start_date = datetime(2024, 1, 1)
days = 90
dates = [start_date + timedelta(days=i) for i in range(days)]

# Helper to build dataframe
def build_df(dates, gen_kwh, cap_mw, fuel_type, plant_id):
    return pd.DataFrame({
        'date': [d.strftime('%Y-%m-%d') for d in dates],
        'plant_id': plant_id,
        'actual_generation': np.round(gen_kwh, 2),
        'capacity_mw': cap_mw,
        'fuel_type': fuel_type
    })

# 1. SOLAR NORMAL (Solar irradiance curve + natural cloud noise)
np.random.seed(101)
cap_solar = 10.0  # 10 MW -> Max daily kWh = 10 * 1000 * 24 = 240,000
max_kwh_solar = cap_solar * 1000 * 24
solar_cuf = 0.22 + 0.04 * np.sin(np.linspace(0, 2*np.pi, days)) + np.random.normal(0, 0.015, days)
solar_cuf = np.clip(solar_cuf, 0.10, 0.35)
solar_normal_gen = max_kwh_solar * solar_cuf
df_solar_normal = build_df(dates, solar_normal_gen, cap_solar, 'Solar', 'SOLAR_TEST_NORM_01')
df_solar_normal.to_csv(os.path.join(OUT_DIR, 'solar_normal.csv'), index=False)

# 2. SOLAR ANOMALOUS (Step-Jump Anomaly: Sudden 60% unnatural shift on day 45)
solar_anom_gen = solar_normal_gen.copy()
solar_anom_gen[45:] = solar_anom_gen[45:] * 1.65  # Sudden non-physical step-up in generation
df_solar_anom = build_df(dates, solar_anom_gen, cap_solar, 'Solar', 'SOLAR_TEST_ANOM_01')
df_solar_anom.to_csv(os.path.join(OUT_DIR, 'solar_anomalous.csv'), index=False)

# 3. WIND NORMAL (Wind seasonal pattern + turbulent fluctuations)
np.random.seed(202)
cap_wind = 25.0  # 25 MW -> Max daily kWh = 600,000
max_kwh_wind = cap_wind * 1000 * 24
wind_cuf = 0.30 + 0.08 * np.cos(np.linspace(0, 2*np.pi, days)) + np.random.normal(0, 0.035, days)
wind_cuf = np.clip(wind_cuf, 0.12, 0.65)
wind_normal_gen = max_kwh_wind * wind_cuf
df_wind_normal = build_df(dates, wind_normal_gen, cap_wind, 'Wind', 'WIND_TEST_NORM_01')
df_wind_normal.to_csv(os.path.join(OUT_DIR, 'wind_normal.csv'), index=False)

# 4. WIND ANOMALOUS (DSM-Smoothing Anomaly: Constant perfectly flat generation profile ignoring wind speed variance)
wind_anom_gen = wind_normal_gen.copy()
flat_val = max_kwh_wind * 0.35
wind_anom_gen[30:75] = flat_val  # Perfectly flat line over 45 days (impossible DSM smoothing)
df_wind_anom = build_df(dates, wind_anom_gen, cap_wind, 'Wind', 'WIND_TEST_ANOM_01')
df_wind_anom.to_csv(os.path.join(OUT_DIR, 'wind_anomalous.csv'), index=False)

# 5. HYDRO NORMAL (Monsoon high-flow peak + seasonal tapering)
np.random.seed(303)
cap_hydro = 50.0  # 50 MW -> Max daily kWh = 1,200,000
max_kwh_hydro = cap_hydro * 1000 * 24
hydro_cuf = 0.45 + 0.15 * np.sin(np.linspace(0, np.pi, days)) + np.random.normal(0, 0.02, days)
hydro_cuf = np.clip(hydro_cuf, 0.20, 0.85)
hydro_normal_gen = max_kwh_hydro * hydro_cuf
df_hydro_normal = build_df(dates, hydro_normal_gen, cap_hydro, 'Hydro', 'HYDRO_TEST_NORM_01')
df_hydro_normal.to_csv(os.path.join(OUT_DIR, 'hydro_normal.csv'), index=False)

# 6. HYDRO ANOMALOUS (Impossible-Consistency Anomaly: Identical exact kWh numbers repeated across 15 consecutive days)
hydro_anom_gen = hydro_normal_gen.copy()
exact_identical_val = 542190.00
hydro_anom_gen[40:55] = exact_identical_val  # Exact identical daily figures (data copy-paste fraud)
df_hydro_anom = build_df(dates, hydro_anom_gen, cap_hydro, 'Hydro', 'HYDRO_TEST_ANOM_01')
df_hydro_anom.to_csv(os.path.join(OUT_DIR, 'hydro_anomalous.csv'), index=False)

# 7. BIOMASS NORMAL (Baseload operation with minor maintenance fluctuations)
np.random.seed(404)
cap_biomass = 15.0  # 15 MW -> Max daily kWh = 360,000
max_kwh_biomass = cap_biomass * 1000 * 24
biomass_cuf = 0.65 + np.random.normal(0, 0.03, days)
biomass_cuf = np.clip(biomass_cuf, 0.45, 0.85)
biomass_normal_gen = max_kwh_biomass * biomass_cuf
df_biomass_normal = build_df(dates, biomass_normal_gen, cap_biomass, 'Biomass', 'BIOMASS_TEST_NORM_01')
df_biomass_normal.to_csv(os.path.join(OUT_DIR, 'biomass_normal.csv'), index=False)

# 8. BIOMASS ANOMALOUS (DSM-Smoothing Anomaly: Artificial flatline output followed by abrupt step-jump)
biomass_anom_gen = biomass_normal_gen.copy()
biomass_anom_gen[25:65] = max_kwh_biomass * 0.72  # Unnatural flatline
biomass_anom_gen[65:] = max_kwh_biomass * 0.20   # Abrupt 75% drop step-jump
df_biomass_anom = build_df(dates, biomass_anom_gen, cap_biomass, 'Biomass', 'BIOMASS_TEST_ANOM_01')
df_biomass_anom.to_csv(os.path.join(OUT_DIR, 'biomass_anomalous.csv'), index=False)

print("Generated 8 canonical test CSV files in data/test_samples:")
for f in sorted(os.listdir(OUT_DIR)):
    p = os.path.join(OUT_DIR, f)
    print(f"  - {f} ({os.path.getsize(p)} bytes)")
