# One year of five-minute monitoring data from a residential solar PV–battery system, Capiz, Philippines (Nov 2024 – Oct 2025): descriptive, predictive, and prescriptive analytics

This repository accompanies the manuscript:

> **Descriptive, predictive, and prescriptive analytics of a residential solar photovoltaic–battery system in the Philippines using one year of high-resolution monitoring data.** J. B. Batacandolo, Capiz State University, Roxas City, Capiz, Philippines.

It provides the measured field data, satellite weather, system specifications, analysis code, and result tables needed to reproduce the study. Running the code on the provided data regenerates the reported performance, sizing, and techno-economic results.

---

## Contents

```
PV360_data/
├── README.md                          this file
├── LICENSE.txt                        CC BY 4.0
├── data/
│   ├── measured_5min.csv              raw cleaned 5-min field measurements (primary dataset)
│   ├── daily_with_weather.csv         daily energy totals + NASA POWER GHI and T2M
│   ├── nasa_power_daily.csv           NASA POWER daily GHI and T2M, as downloaded
│   └── system_specifications.json     equipment ratings, itemized cost, tariff, emission factor
├── code/
│   └── pv_analytics.py                reproduces descriptive metrics, sizing sweep, economics
└── results/
    ├── monthly_performance.csv        monthly yield, CF, PR, self-consumption, solar fraction
    ├── battery_sizing_sweep.csv       annual grid import vs battery capacity
    ├── economic_cashflow_25yr.csv     25-year techno-economic cash flow
    ├── forecast_model_comparison.csv  day-ahead ML forecasting: RMSE, MAE, R2 by model
    └── forecast_feature_importance.csv random-forest feature importances
```

## System and site

| Item | Value |
|---|---|
| Location | Roxas City, Capiz, Panay Island, Philippines (≈ 11.59° N, 122.75° E, municipality-level precision) |
| PV array | 5.4 kWp (12 × 450 W monocrystalline modules) |
| Inverter | Deye/Sunsynk-class 5 kW single-phase hybrid |
| Battery | 51.2 V, 300 Ah LiFePO4 (15.36 kWh nominal) |
| Installed cost | PHP 415,832 (battery 150,000; inverter 62,000; modules 60,000; mounting/protection/cabling 43,832; labor 100,000) |
| Distribution utility | Capiz Electric Cooperative (CAPELCO); average tariff PHP 12.70/kWh over the period |
| Logger | Manufacturer cloud platform (Solarman), 5-minute interval |
| Monitoring period | 1 November 2024 – 31 October 2025 |
| Timezone | UTC+08:00 (Philippine Standard Time) |
| Coverage | 92,661 of 105,120 five-minute slots (88.1%) |

## Headline measured results (5.4 kWp basis)

Annual PV generation 6,299 kWh; consumption 5,758 kWh; grid import 520 kWh. Specific yield 1,166 kWh/kWp; capacity factor 13.3%; performance ratio 0.67 (GHI basis). Direct self-consumption 41.5%; battery-enabled solar fraction 91.0%. Day-ahead ML forecasting R² 0.38 (irradiance dominant). Battery sizing knee at 10–12.5 kWh. Techno-economics: 6.0-year payback, 18.3% IRR, discounted LCOE ≈ PHP 6.7/kWh, 3.16 t CO₂/yr avoided.

## Data dictionary

### data/measured_5min.csv  (primary dataset, 92,661 rows)
| Column | Unit | Description |
|---|---|---|
| timestamp | — | Local time, UTC+08:00, `YYYY-MM-DD HH:MM:SS` |
| pv_production_W | W | Instantaneous PV generation |
| consumption_W | W | Instantaneous whole-home load (metered at the inverter, upstream of the grid tie = true household demand) |
| grid_power_W | W | Net grid power at the point of common coupling |
| import_power_W | W | Power drawn from the grid |
| feedin_power_W | W | Power exported to the grid (near zero; self-consumption configuration) |

Energy totals use time-weighted integration: each power sample is multiplied by the interval to the next sample, capped at 15 minutes, so logger gaps are not extrapolated.

### data/daily_with_weather.csv  (364 rows)
`date`, `prod_e` (PV kWh/day), `cons_e` (load kWh/day), `buy_e` (grid import kWh/day), `self_e` (direct self-consumption kWh/day), `n` (5-min records), `maxp` (daily peak load W), `coverage` (fraction of 288 slots), `ghi` (NASA POWER daily GHI, kWh/m²/day), `t2m` (daily mean 2-m air temperature, °C).

### data/nasa_power_daily.csv
`YEAR`, `MO`, `DY`, `ALLSKY_SFC_SW_DWN` (GHI, kWh/m²/day), `T2M` (°C). Source: NASA POWER (https://power.larc.nasa.gov), point query at the site.

### results/monthly_performance.csv
`ym`, `pv_kWh`, `load_kWh`, `import_kWh`, `self_kWh`, `specific_yield_kWh_kWp`, `capacity_factor_pct`, `performance_ratio`, `self_consumption_ratio_pct`, `solar_fraction_pct` — all on the 5.4 kWp rating.

### results/battery_sizing_sweep.csv, economic_cashflow_25yr.csv, forecast_model_comparison.csv, forecast_feature_importance.csv
Archived model outputs; column names are self-describing. Grid emission factor 0.6032 kg CO₂/kWh (Philippine grid).

## Reproducing the results

```bash
cd code
python pv_analytics.py        # requires Python 3.9+, numpy, pandas
```

This regenerates the descriptive metrics, the battery-sizing sweep, and the techno-economic figures. The predictive (machine-learning forecasting) layer requires scikit-learn; its archived output is `results/forecast_model_comparison.csv`.

## Ethics and privacy

The dataset consists of the corresponding author's own household measurements, shared with consent. Location is reported at municipality-level precision only. No third-party personal data are included.

## Acknowledgement of tools

Data analysis scripting, result tabulation, and documentation in this repository were prepared with the assistance of a generative AI tool (Claude, Anthropic) under the author's oversight and verification; the measurements themselves are original instrument records. This mirrors the generative-AI disclosure in the accompanying manuscript.

## Citation and license

Please cite the accompanying manuscript and this repository. Released under CC BY 4.0 (see `LICENSE.txt`).
