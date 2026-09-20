#!/usr/bin/env python3
"""
validate_lstm.py — Dual validation for LSTM anomaly detection model.

Test A (Synthetic Ground Truth):
  Run inference on all 32 synthetic plants. Check whether reconstruction
  error spikes during injected anomaly windows and stays low for clean
  plants + hard-negative cases.

Test B (Real-Data Generalization):
  Run inference on real solar (anikannal) and wind (T1.csv) data that
  the model never trained on. Compare reconstruction error distribution
  to the clean synthetic baseline.

Usage (run from backend/ directory):
    python -m ml.validate_lstm
"""

import os
import json
import pickle
import logging
from typing import Dict, List, Tuple, Optional

import numpy as np
import pandas as pd
import torch
from sklearn.preprocessing import StandardScaler

from ml.train_lstm import LSTMAnomalyModel, SEQ_LENGTH, HIDDEN_SIZE, NUM_LAYERS, DROPOUT

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)


# ─── Inference Helpers ────────────────────────────────────────────────────────

def load_model_and_scaler() -> Tuple[LSTMAnomalyModel, StandardScaler, dict]:
    """Load trained model, scaler, and training stats."""
    model = LSTMAnomalyModel(hidden_size=HIDDEN_SIZE, num_layers=NUM_LAYERS, dropout=DROPOUT)
    model.load_state_dict(torch.load("ml/lstm_anomaly_model.pt", map_location="cpu", weights_only=True))
    model.eval()

    with open("ml/lstm_scaler.pkl", "rb") as f:
        scaler = pickle.load(f)

    with open("ml/training_stats.json") as f:
        stats = json.load(f)

    return model, scaler, stats


def compute_reconstruction_errors(model: LSTMAnomalyModel, sequence: np.ndarray,
                                   seq_length: int = SEQ_LENGTH) -> np.ndarray:
    """Compute per-timestep reconstruction errors for a single plant sequence.

    Returns array of length (len(sequence) - seq_length), where each entry
    is the absolute prediction error for the corresponding day.
    """
    if len(sequence) <= seq_length:
        return np.array([])

    model.eval()
    
    # Create all windows at once
    n_windows = len(sequence) - seq_length
    # Create a strided view for efficiency (or just a loop of slices)
    X = np.empty((n_windows, seq_length))
    Y = np.empty(n_windows)
    for i in range(n_windows):
        X[i] = sequence[i:i + seq_length]
        Y[i] = sequence[i + seq_length]

    # Batch process through model
    with torch.no_grad():
        x_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(2)
        y_true = Y
        
        # We can just process the whole batch at once since it's small enough (2700 windows)
        # but to be safe we'll use a chunk size of 512
        chunk_size = 512
        errors = []
        for i in range(0, n_windows, chunk_size):
            chunk = x_tensor[i:i + chunk_size]
            y_pred = model(chunk).numpy()
            y_chunk_true = y_true[i:i + chunk_size]
            errors.extend(np.abs(y_pred - y_chunk_true))

    return np.array(errors)


def compute_windowed_max_error(errors: np.ndarray, dates: pd.DatetimeIndex,
                                start_date: str, end_date: str,
                                seq_length: int = SEQ_LENGTH) -> float:
    """Compute max reconstruction error within a specific date window."""
    # errors[i] corresponds to dates[i + seq_length]
    error_dates = dates[seq_length:]
    if len(error_dates) != len(errors):
        error_dates = error_dates[:len(errors)]

    mask = (error_dates >= pd.Timestamp(start_date)) & (error_dates <= pd.Timestamp(end_date))
    if mask.sum() == 0:
        return 0.0
    return float(errors[mask].max())


def check_persistence(errors: np.ndarray, threshold: float) -> bool:
    """Check if the error sequence meets the persistence criteria for anomaly flagging.
    
    Rules:
    (a) 3+ consecutive 30-day windows exceed the threshold.
    (b) > 15% of windows in any rolling 365-day span exceed the threshold.
    """
    window_size = 30
    n_windows = len(errors) - window_size
    if n_windows <= 0:
        return False
        
    window_maxes = np.array([np.max(errors[j:j+window_size]) for j in range(n_windows)])
    exceeds = window_maxes > threshold
    
    # Rule (a) 3+ consecutive windows
    consecutive = 0
    for val in exceeds:
        if val:
            consecutive += 1
            if consecutive >= 3:
                return True
        else:
            consecutive = 0
            
    # Rule (b) > 15% in any rolling 365-day span
    span_size = 365
    if len(exceeds) >= span_size:
        for j in range(len(exceeds) - span_size + 1):
            if exceeds[j:j+span_size].mean() > 0.15:
                return True
    else:
        if len(exceeds) > 0 and exceeds.mean() > 0.15:
            return True
            
    return False


# ─── Test A: Synthetic Ground Truth ───────────────────────────────────────────

def test_a_synthetic(model: LSTMAnomalyModel, scaler: StandardScaler,
                      stats: dict) -> pd.DataFrame:
    """Test A: Evaluate model on all 32 synthetic plants against ground truth."""
    logger.info("=" * 60)
    logger.info("  TEST A: Synthetic Ground Truth Validation")
    logger.info("=" * 60)

    data_path = os.path.join("..", "data", "raw", "cea_daily_generation_2019_2026.csv")
    gt_path = os.path.join("..", "data", "anomaly_ground_truth.json")

    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])

    with open(gt_path) as f:
        ground_truth = json.load(f)

    # Build lookup: plant_id -> anomaly spec
    gt_lookup: Dict[str, dict] = {}
    for gt in ground_truth:
        gt_lookup[gt["plant_id"]] = gt

    # Thresholds for comparison
    global_threshold = stats["train_error_p95"]
    logger.info(f"Old global anomaly threshold (train P95): {global_threshold:.4f}")

    results = []
    for plant_id in sorted(df["plant_id"].unique()):
        plant_df = df[df["plant_id"] == plant_id].sort_values("date")
        dates = plant_df["date"]
        fuel_type = plant_df["fuel_type"].iloc[0]
        
        # The three thresholds
        daily_threshold = stats.get(f"train_error_p95_daily_{fuel_type}", global_threshold)
        window_threshold = stats.get(f"train_error_p95_window_{fuel_type}", global_threshold)
        
        # Use window-max threshold for actual flagging logic
        threshold = window_threshold

        # Normalize same way as training: CUF then scale
        capacity_mw = plant_df["capacity_mw"].iloc[0]
        cuf = plant_df["actual_generation"].values / (capacity_mw * 24)
        scaled = scaler.transform(cuf.reshape(-1, 1)).flatten()

        # Compute errors
        errors = compute_reconstruction_errors(model, scaled)

        if len(errors) == 0:
            continue

        # Overall stats
        max_error = float(errors.max())
        mean_error = float(errors.mean())
        p95_error = float(np.percentile(errors, 95))

        # Check against ground truth
        gt = gt_lookup.get(plant_id)
        if gt is not None:
            anomaly_type = gt["anomaly_type"]
            should_flag = gt["should_flag"]
            max_in_window = compute_windowed_max_error(
                errors, dates, gt["start_date"], gt["end_date"]
            )
        else:
            anomaly_type = "none"
            should_flag = False
            max_in_window = 0.0
            
        # New persistence-based flagging
        flagged = check_persistence(errors, threshold)
        
        # Backward-compatibility logic for comparison
        old_flagged = max_error > global_threshold
        daily_flagged = max_error > daily_threshold
        
        if should_flag:
            correct = flagged
            old_correct = old_flagged
            daily_correct = daily_flagged
        else:
            correct = not flagged
            old_correct = not old_flagged
            daily_correct = not daily_flagged

        results.append({
            "plant_id": plant_id,
            "fuel_type": fuel_type,
            "anomaly_injected": anomaly_type if gt else "N",
            "should_flag": "Y" if (gt and should_flag) else "N",
            "max_recon_error": round(max_error, 4),
            "max_error_in_window": round(max_in_window, 4) if gt else "-",
            "flagged_persistence": "Y" if flagged else "N",
            "correct_persistence": "Y" if correct else "N",
            "correct_daily": "Y" if daily_correct else "N",
            "correct_old": "Y" if old_correct else "N",
        })

    results_df = pd.DataFrame(results)

    # Print results table
    logger.info("\n" + results_df.to_string(index=False))

    # Summary
    n_correct = sum(1 for r in results if r["correct_persistence"] == "Y")
    n_daily_correct = sum(1 for r in results if r["correct_daily"] == "Y")
    n_old_correct = sum(1 for r in results if r["correct_old"] == "Y")
    n_total = len(results)
    logger.info(f"\nAccuracy (persistence rule + window-max threshold): {n_correct}/{n_total} ({n_correct / n_total * 100:.0f}%)")
    logger.info(f"Accuracy (max_error > daily P95 threshold): {n_daily_correct}/{n_total} ({n_daily_correct / n_total * 100:.0f}%)")
    logger.info(f"Accuracy (max_error > old global threshold): {n_old_correct}/{n_total} ({n_old_correct / n_total * 100:.0f}%)")

    # Breakdown
    tampered = [r for r in results if r["should_flag"] == "Y"]
    hard_neg = [r for r in results if r["anomaly_injected"] not in ("none", "N") and r["should_flag"] == "N"]
    clean = [r for r in results if r["anomaly_injected"] in ("none", "N")]

    tampered_correct = sum(1 for r in tampered if r["correct_persistence"] == "Y")
    hard_neg_correct = sum(1 for r in hard_neg if r["correct_persistence"] == "Y")
    clean_correct = sum(1 for r in clean if r["correct_persistence"] == "Y")

    logger.info(f"  Tampered plants (should flag): {tampered_correct}/{len(tampered)}")
    logger.info(f"  Hard negatives (should NOT flag): {hard_neg_correct}/{len(hard_neg)}")
    logger.info(f"  Clean plants (should NOT flag): {clean_correct}/{len(clean)}")

    return results_df


# ─── Test B: Real-Data Generalization ─────────────────────────────────────────

def test_b_real_data(model: LSTMAnomalyModel, scaler: StandardScaler,
                      stats: dict) -> pd.DataFrame:
    """Test B: Run inference on real solar and wind data the model never saw."""
    logger.info("\n" + "=" * 60)
    logger.info("  TEST B: Real-Data Generalization Check")
    logger.info("=" * 60)

    results = []
    
    global_threshold = stats["train_error_p95"]
    solar_threshold = stats.get("train_error_p95_window_Solar", global_threshold)
    wind_threshold = stats.get("train_error_p95_window_Wind", global_threshold)

    # ── Real Solar: Plant_1_Generation_Data.csv ──
    solar_path = os.path.join("..", "data", "raw", "Plant_1_Generation_Data.csv")
    if os.path.exists(solar_path):
        logger.info("\nProcessing real solar data (anikannal Plant 4135001)...")
        solar = pd.read_csv(solar_path)
        solar["DATE_TIME"] = pd.to_datetime(solar["DATE_TIME"], format="%d-%m-%Y %H:%M")
        solar["date"] = solar["DATE_TIME"].dt.date

        # Aggregate: max DAILY_YIELD per inverter per day, then sum across inverters
        daily_inv = solar.groupby(["PLANT_ID", "date", "SOURCE_KEY"])["DAILY_YIELD"].max().reset_index()
        daily_plant = daily_inv.groupby(["PLANT_ID", "date"])["DAILY_YIELD"].sum().reset_index()
        daily_plant = daily_plant.sort_values("date")

        # Normalize by capacity (estimated ~10 MW per Kaggle docs)
        # But our CUF > 1 at 10 MW, so estimate from max daily yield
        # 22 inverters, each ~500 kW = ~11 MW capacity
        # Actually: max daily = 193770 kWh. For ~11 MW plant: CUF = 193770/(11000*24) = 0.73
        # That's high but possible for peak Indian summer. Use 11 MW.
        estimated_capacity_kw = 11000  # 11 MW
        cuf = daily_plant["DAILY_YIELD"].values / (estimated_capacity_kw * 24 / 1000)  # kWh to MWh capacity

        # Wait — DAILY_YIELD is in kWh, capacity is in MW, so:
        # CUF = total_kWh / (capacity_kW * 24) = total_kWh / (11000 * 24)
        cuf = daily_plant["DAILY_YIELD"].values / (estimated_capacity_kw * 24)

        scaled = scaler.transform(cuf.reshape(-1, 1)).flatten()
        errors = compute_reconstruction_errors(model, scaled)

        if len(errors) > 0:
            results.append({
                "dataset": "Solar (anikannal Plant 4135001)",
                "source_file": "Plant_1_Generation_Data.csv",
                "n_days": len(daily_plant),
                "n_windows": len(errors),
                "error_mean": round(float(errors.mean()), 4),
                "error_std": round(float(errors.std()), 4),
                "error_p50": round(float(np.percentile(errors, 50)), 4),
                "error_p90": round(float(np.percentile(errors, 90)), 4),
                "error_p95": round(float(np.percentile(errors, 95)), 4),
                "error_max": round(float(errors.max()), 4),
                "solar_p95_threshold": round(solar_threshold, 4),
                "flagged_persistence": "Y" if check_persistence(errors, solar_threshold) else "N",
            })
            logger.info(f"  Solar — mean error: {errors.mean():.4f}, P95: {np.percentile(errors, 95):.4f}, "
                        f"max: {errors.max():.4f}")
            logger.info(f"  Flagged by persistence rule: {results[-1]['flagged_persistence']}")
        else:
            logger.warning("  Solar: insufficient data for windowed inference")

    # ── Real Wind: T1.csv ──
    wind_path = os.path.join("..", "data", "raw", "T1.csv")
    if os.path.exists(wind_path):
        logger.info("\nProcessing real wind data (T1.csv, ~3.6 MW turbine)...")
        wind = pd.read_csv(wind_path)
        wind["datetime"] = pd.to_datetime(wind["Date/Time"], format="%d %m %Y %H:%M")
        wind["date"] = wind["datetime"].dt.date

        daily_wind = wind.groupby("date")["LV ActivePower (kW)"].agg(["sum", "count"]).reset_index()
        daily_wind.columns = ["date", "power_sum", "count"]
        daily_wind["daily_kwh"] = daily_wind["power_sum"] * (10.0 / 60.0)
        daily_wind = daily_wind[daily_wind["count"] >= 100].sort_values("date")

        # Normalize by capacity: 3600 kW rated
        cuf = daily_wind["daily_kwh"].values / (3600 * 24)
        scaled = scaler.transform(cuf.reshape(-1, 1)).flatten()
        errors = compute_reconstruction_errors(model, scaled)

        if len(errors) > 0:
            results.append({
                "dataset": "Wind (T1.csv SCADA turbine)",
                "source_file": "T1.csv",
                "n_days": len(daily_wind),
                "n_windows": len(errors),
                "error_mean": round(float(errors.mean()), 4),
                "error_std": round(float(errors.std()), 4),
                "error_p50": round(float(np.percentile(errors, 50)), 4),
                "error_p90": round(float(np.percentile(errors, 90)), 4),
                "error_p95": round(float(np.percentile(errors, 95)), 4),
                "error_max": round(float(errors.max()), 4),
                "wind_p95_threshold": round(wind_threshold, 4),
                "flagged_persistence": "Y" if check_persistence(errors, wind_threshold) else "N",
            })
            logger.info(f"  Wind — mean error: {errors.mean():.4f}, P95: {np.percentile(errors, 95):.4f}, "
                        f"max: {errors.max():.4f}")
            logger.info(f"  Flagged by persistence rule: {results[-1]['flagged_persistence']}")
        else:
            logger.warning("  Wind: insufficient data for windowed inference")

    results_df = pd.DataFrame(results)

    # Interpretation
    logger.info("\n--- Interpretation ---")
    for row in results:
        flagged = row["flagged_persistence"]
        logger.info(f"  {row['dataset']}: Flagged = {flagged}")

    return results_df


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    model, scaler, stats = load_model_and_scaler()

    logger.info(f"Training stats: {json.dumps(stats, indent=2)}")

    # Test A
    test_a_results = test_a_synthetic(model, scaler, stats)

    # Test B
    test_b_results = test_b_real_data(model, scaler, stats)

    # Save results
    os.makedirs("ml", exist_ok=True)
    test_a_results.to_csv("ml/test_a_results.csv", index=False)
    test_b_results.to_csv("ml/test_b_results.csv", index=False)
    logger.info(f"\nSaved Test A results to ml/test_a_results.csv")
    logger.info(f"Saved Test B results to ml/test_b_results.csv")


if __name__ == "__main__":
    main()
