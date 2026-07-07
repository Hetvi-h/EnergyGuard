import os
import pandas as pd
import numpy as np
from datetime import date, timedelta

os.makedirs('data/raw', exist_ok=True)
plants = ['EG_AUTO_1A2B3C', 'EG_04298', 'EG_00001', 'EG_00002', 'EG_00003']
start_date = date(2019, 1, 1)
end_date = date(2026, 1, 1)
days = (end_date - start_date).days

records = []
for plant in plants:
    base_gen = np.random.uniform(100, 500)
    for i in range(days):
        current_date = start_date + timedelta(days=i)
        # Add some seasonality and noise
        season = np.sin(i * 2 * np.pi / 365) * 50
        noise = np.random.normal(0, 10)
        gen = max(0, base_gen + season + noise)
        records.append({
            'date': current_date.isoformat(),
            'plant_name': plant,
            'actual_generation': gen
        })

df = pd.DataFrame(records)
df.to_csv('data/raw/cea_daily_generation_2019_2026.csv', index=False)
print("Mock data generated at data/raw/cea_daily_generation_2019_2026.csv")
