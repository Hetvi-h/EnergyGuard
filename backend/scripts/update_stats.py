import os
import json
import pickle
import numpy as np
import pandas as pd
import torch

from ml.train_lstm import LSTMAnomalyModel, SEQ_LENGTH, HIDDEN_SIZE, NUM_LAYERS, DROPOUT

device = torch.device("cpu")

with open("ml/training_stats.json", "r") as f:
    stats = json.load(f)

model = LSTMAnomalyModel(hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT)
model.load_state_dict(torch.load("ml/lstm_anomaly_model.pt", map_location=device, weights_only=True))
model.eval()

with open("ml/lstm_scaler.pkl", "rb") as f:
    scaler = pickle.load(f)

data_path = os.path.join("..", "data", "raw", "cea_daily_generation_2019_2026.csv")
gt_path = os.path.join("..", "data", "anomaly_ground_truth.json")

df = pd.read_csv(data_path)
df["date"] = pd.to_datetime(df["date"])
df["cuf"] = df["actual_generation"] / (df["capacity_mw"] * 24)

with open(gt_path) as f:
    ground_truth = json.load(f)
anomaly_plant_ids = {gt["plant_id"] for gt in ground_truth}

clean_pids = [pid for pid in df["plant_id"].unique() if pid not in anomaly_plant_ids]
# Fix hard-negative training gap by including them for threshold calculation
hard_negatives = [gt["plant_id"] for gt in ground_truth if not gt["should_flag"]]
clean_pids.extend(hard_negatives)
clean_pids = list(set(clean_pids))

fuel_type_errors = {"Solar": [], "Wind": [], "Hydro": [], "Biomass": []}
fuel_type_window_max_errors = {"Solar": [], "Wind": [], "Hydro": [], "Biomass": []}

with torch.no_grad():
    for pid in clean_pids:
        plant_df = df[df["plant_id"] == pid].sort_values("date")
        ft = plant_df["fuel_type"].iloc[0]
        cuf = plant_df["cuf"].values
        scaled = scaler.transform(cuf.reshape(-1, 1)).flatten()
        
        n_windows = len(scaled) - SEQ_LENGTH
        if n_windows <= 0: continue
        
        X = np.empty((n_windows, SEQ_LENGTH))
        Y = np.empty(n_windows)
        for i in range(n_windows):
            X[i] = scaled[i:i + SEQ_LENGTH]
            Y[i] = scaled[i + SEQ_LENGTH]
            
        x_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(2)
        y_pred = model(x_tensor).numpy()
        errors = np.abs(y_pred.flatten() - Y)
        
        fuel_type_errors[ft].extend(errors.tolist())
        
        # Calculate sliding 30-day window max errors
        window_size = 30
        if len(errors) > window_size:
            window_maxes = [np.max(errors[j:j+window_size]) for j in range(len(errors) - window_size)]
            fuel_type_window_max_errors[ft].extend(window_maxes)

for ft, errs in fuel_type_errors.items():
    if len(errs) > 0:
        stats[f"train_error_p95_daily_{ft}"] = float(np.percentile(errs, 95))
        stats[f"train_error_p95_{ft}"] = stats[f"train_error_p95_daily_{ft}"] # Keep old key for compatibility
        print(f"{ft} train P95 daily error: {stats[f'train_error_p95_daily_{ft}']:.4f}")

for ft, w_errs in fuel_type_window_max_errors.items():
    if len(w_errs) > 0:
        stats[f"train_error_p95_window_{ft}"] = float(np.percentile(w_errs, 95))
        print(f"{ft} train P95 30-day window max error: {stats[f'train_error_p95_window_{ft}']:.4f}")

with open("ml/training_stats.json", "w") as f:
    json.dump(stats, f, indent=2)

print("Stats updated successfully.")
