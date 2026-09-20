"""
Descriptive, predictive, and prescriptive analytics of a residential PV-battery system.

Reproduces the core results in:
  "Descriptive, predictive, and prescriptive analytics of a residential solar
   photovoltaic-battery system in the Philippines using one year of high-resolution
   monitoring data." J. B. Batacandolo.

Inputs (../data/):
  measured_5min.csv          - 5-minute PV production, consumption, grid exchange (W)
  daily_with_weather.csv     - daily energy totals + NASA POWER GHI and T2M
  system_specifications.json - equipment ratings, costs, tariff, emission factor

Outputs (printed; and see ../results/ for the archived result tables):
  - Descriptive:  annual & monthly specific yield, capacity factor, performance ratio,
                  self-consumption ratio, solar fraction (IEC 61724-1 style)
  - Prescriptive: battery-capacity sizing sweep (annual grid import vs capacity)
  - Prescriptive: 25-year techno-economic cash flow (payback, NPV, IRR, LCOE, CO2)

The predictive layer (ML forecasting) is provided separately as forecast_models.py
because it requires scikit-learn; its archived output is results/forecast_model_comparison.csv.

Requires: numpy, pandas (Python 3.9+).  Run:  python pv_analytics.py
"""
import numpy as np, pandas as pd, json, os
HERE=os.path.dirname(__file__); DATA=os.path.join(HERE,'..','data')
spec=json.load(open(os.path.join(DATA,'system_specifications.json')))
KWP=spec['PV_kWp']; CAPEX=spec['installed_cost_PHP']; TARIFF=spec['tariff_PHP_per_kWh']; EF=spec['grid_emission_factor_kgCO2_per_kWh']

# ---- Load 5-minute data, time-weighted energy integration ----
d=pd.read_csv(os.path.join(DATA,'measured_5min.csv'),parse_dates=['timestamp']).sort_values('timestamp').reset_index(drop=True)
for c in ['pv_production_W','consumption_W','import_power_W','feedin_power_W']:
    d[c]=pd.to_numeric(d[c],errors='coerce').fillna(0)
dt=d['timestamp'].diff().shift(-1).dt.total_seconds().div(3600).clip(upper=0.25).fillna(1/12)  # hours to next sample, capped 15 min
kwh=lambda w: (w*dt/1000)
d['pv_kWh']=kwh(d.pv_production_W); d['load_kWh']=kwh(d.consumption_W)
d['import_kWh']=kwh(d.import_power_W)
d['self_kWh']=kwh(np.minimum(d.pv_production_W,d.consumption_W))

ann_pv=d.pv_kWh.sum(); ann_load=d.load_kWh.sum(); ann_imp=d.import_kWh.sum(); ann_self=d.self_kWh.sum()
print('=== DESCRIPTIVE (annual) ===')
print(f'PV generation      : {ann_pv:,.0f} kWh')
print(f'Consumption        : {ann_load:,.0f} kWh')
print(f'Grid import        : {ann_imp:,.0f} kWh')
print(f'Specific yield     : {ann_pv/KWP:,.0f} kWh/kWp')
print(f'Capacity factor    : {ann_pv/(KWP*8760)*100:.1f} %')
print(f'Direct self-consump: {ann_self/ann_pv*100:.1f} %')
print(f'Solar fraction     : {(ann_load-ann_imp)/ann_load*100:.1f} %')

# Performance ratio (GHI basis) from daily weather file
dd=pd.read_csv(os.path.join(DATA,'daily_with_weather.csv'))
good=dd[dd['coverage']>=0.85]
print(f'Performance ratio  : {good.prod_e.sum()/KWP/good.ghi.sum():.3f} (GHI basis, coverage>=85%)')

# ---- PRESCRIPTIVE 1: battery sizing sweep (ideal dispatch, 90% DoD, 95% one-way) ----
p=d.pv_production_W.values; c=d.consumption_W.values; dth=dt.values
def import_for(cap, eta=0.95, dod=0.90):
    if cap==0: return float(np.sum(np.maximum(c-p,0)*dth)/1000)
    soc=cap*0.5; usable=cap*dod; imp=0.0
    for i in range(len(p)):
        net=(p[i]-c[i])*dth[i]/1000
        if net>=0:
            ch=min(net,(usable-soc)/eta); soc+=ch*eta
        else:
            dis=min(-net,soc*eta); soc-=dis/eta; imp+=(-net)-dis
    return imp
print('\n=== PRESCRIPTIVE: battery sizing sweep (ideal dispatch) ===')
print(f'{"cap_kWh":>8}{"grid_import_kWh":>16}{"solar_fraction_%":>18}')
for cap in [0,5,10,12.5,15.36,20]:
    imp=import_for(cap); print(f'{cap:>8}{imp:>16.0f}{(ann_load-imp)/ann_load*100:>18.1f}')

# ---- PRESCRIPTIVE 2: 25-year techno-economic model ----
avoid=ann_load-520.0  # measured avoided purchases (installed battery)
ESC,DEG,DISC,LIFE=0.04,0.005,0.07,25; BREPL=spec['cost_breakdown_PHP']['battery']*0.8
npv=-CAPEX; cum=-CAPEX; payback=None
for y in range(1,LIFE+1):
    sav=avoid*((1-DEG)**(y-1))*TARIFF*((1+ESC)**(y-1)); out=BREPL if y==12 else 0
    cf=sav-out; cum+=cf; npv+=cf/((1+DISC)**y)
    if payback is None and cum>0: payback=y
irr=next((r for r in np.arange(0.01,0.4,0.0005) if sum(cf/(1+r)**i for i,cf in enumerate([-CAPEX]+[avoid*((1-DEG)**(y-1))*TARIFF*((1+ESC)**(y-1))-(BREPL if y==12 else 0) for y in range(1,LIFE+1)]))<0),None)
lt_gen=sum(ann_pv*(1-DEG)**(y-1) for y in range(1,LIFE+1))
disc_gen=sum(ann_pv*(1-DEG)**(y-1)/(1+DISC)**y for y in range(1,LIFE+1))
lcoe=(CAPEX+BREPL/(1+DISC)**12)/disc_gen
print('\n=== PRESCRIPTIVE: techno-economics ===')
print(f'Year-1 avoided purchase: {avoid:,.0f} kWh = PHP {avoid*TARIFF:,.0f}')
print(f'Simple payback: {payback} yr | NPV(7%): PHP {npv:,.0f} | IRR: {irr*100:.1f} %')
print(f'Discounted LCOE: PHP {lcoe:.2f}/kWh vs tariff PHP {TARIFF:.2f}/kWh')
print(f'CO2 avoided: {avoid*EF/1000:.2f} t/yr')
