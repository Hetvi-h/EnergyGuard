import pandas as pd
from ml.fraud_scorer import score_plant

df = pd.read_csv('../data/plant_master_registry.csv')
test_ids = ['EG_03798', 'EG_03799', 'EG_01963', 'EG_00002', 'EG_01399', 'EG_01975', 'EG_01123', 'EG_01694', 'EG_00369']

for pid in test_ids:
    plant = df[df['plant_id'] == pid].iloc[0]
    res = score_plant(plant.to_dict())
    
    print(f"ID: {pid}")
    print(f"Name: {plant['plant_name']}")
    print(f"Cap: {plant['capacity_mw']} | Year: {plant['commissioning_year']}")
    print(f"Legacy UI Flag: {res.get('is_legacy_infrastructure', False)}")
    print('-'*30)
