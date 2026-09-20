#!/usr/bin/env python3
"""
train_lstm.py — Train an LSTM autoencoder for generation anomaly detection.

Architecture: Single-feature LSTM predicting next-day generation from a
30-day sliding window. Reconstruction error (prediction error) serves as
the anomaly score — high error = unusual pattern = potential fraud.

Key design decisions:
  - Windows are grouped by plant_id (never spanning two plants)
  - Generation is normalized by capacity (CUF-based, not absolute MWh)
  - Only clean plants (no injected anomalies) used for training
  - Early stopping with patience=5 on held-out validation set
  - Saves model, scaler, and training metadata for inference pipeline

Usage (run from backend/ directory):
    python -m ml.train_lstm
"""

import os
import json
import pickle
import logging
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
logger = logging.getLogger(__name__)

SEQ_LENGTH = 30
BATCH_SIZE = 64
HIDDEN_SIZE = 128
NUM_LAYERS = 2
DROPOUT = 0.2
LR = 0.001
MAX_EPOCHS = 30
PATIENCE = 5
VALIDATION_SPLIT = 0.1


# ─── Dataset ──────────────────────────────────────────────────────────────────

class GenerationDataset(Dataset):
    """Sliding-window dataset for per-plant generation sequences.

    BUG FIX: Windows are created within each plant's time series separately,
    never spanning the boundary between two different plants.
    """

    def __init__(self, plant_sequences: List[np.ndarray], seq_length: int):
        """
        Args:
            plant_sequences: List of 1D arrays, one per plant (already scaled).
            seq_length: Number of days in each input window.
        """
        self.seq_length = seq_length
        self.windows: List[Tuple[np.ndarray, float]] = []

        for seq in plant_sequences:
            if len(seq) <= seq_length:
                continue
            for i in range(len(seq) - seq_length):
                x = seq[i : i + seq_length]
                y = seq[i + seq_length]
                self.windows.append((x, y))

    def __len__(self) -> int:
        return len(self.windows)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor]:
        x, y = self.windows[idx]
        return (
            torch.tensor(x, dtype=torch.float32).unsqueeze(1),  # (seq_len, 1)
            torch.tensor(y, dtype=torch.float32),
        )


# ─── Model ────────────────────────────────────────────────────────────────────

class LSTMAnomalyModel(nn.Module):
    """LSTM-based next-day prediction model for anomaly detection."""

    def __init__(self, input_size: int = 1, hidden_size: int = HIDDEN_SIZE, num_layers: int = NUM_LAYERS,
                 dropout: float = DROPOUT):
        super().__init__()
        self.lstm = nn.LSTM(
            input_size=input_size,
            hidden_size=hidden_size,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])  # Use last hidden state
        return out.squeeze(1)


# ─── Data Loading ─────────────────────────────────────────────────────────────

def load_and_prepare_data(data_path: str, ground_truth_path: str
                          ) -> Tuple[List[np.ndarray], List[np.ndarray], StandardScaler, List[str]]:
    """Load CSV, normalize by capacity, split into clean train/val plant sequences.

    Returns:
        train_sequences: List of scaled 1D arrays (one per clean plant, ~90%)
        val_sequences: List of scaled 1D arrays (one per clean plant, ~10%)
        scaler: Fitted StandardScaler
        clean_plant_ids: List of plant IDs used for training
    """
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data not found at {data_path}")

    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df = df.sort_values(["plant_id", "date"])

    # Load ground truth to exclude anomalous plants from training
    anomaly_plant_ids = set()
    if os.path.exists(ground_truth_path):
        with open(ground_truth_path) as f:
            ground_truth = json.load(f)
        anomaly_plant_ids = {gt["plant_id"] for gt in ground_truth}
        logger.info(f"Excluding {len(anomaly_plant_ids)} anomalous plants from training: {anomaly_plant_ids}")

    # Normalize by capacity: actual_generation / (capacity_mw * 24) = CUF
    # This way the model learns CUF patterns, not absolute MWh
    df["cuf"] = df["actual_generation"] / (df["capacity_mw"] * 24)

    # Extract clean plant sequences
    clean_plant_ids = [pid for pid in df["plant_id"].unique() if pid not in anomaly_plant_ids]
    logger.info(f"Training on {len(clean_plant_ids)} clean plants")

    # Collect all clean CUF values for scaler fitting
    all_clean_cuf = []
    plant_sequences_raw = []
    for pid in clean_plant_ids:
        plant_df = df[df["plant_id"] == pid].sort_values("date")
        vals = plant_df["cuf"].values
        plant_sequences_raw.append(vals)
        all_clean_cuf.extend(vals.tolist())

    # Fit scaler on all clean data
    scaler = StandardScaler()
    all_clean_arr = np.array(all_clean_cuf).reshape(-1, 1)
    scaler.fit(all_clean_arr)

    # Scale each plant sequence
    scaled_sequences = []
    for seq in plant_sequences_raw:
        scaled = scaler.transform(seq.reshape(-1, 1)).flatten()
        scaled_sequences.append(scaled)

    # Split into train/val by plant (not by random sample — keeps plant integrity)
    n_val = max(1, int(len(scaled_sequences) * VALIDATION_SPLIT))
    rng = np.random.default_rng(seed=42)
    indices = rng.permutation(len(scaled_sequences))
    val_idx = set(indices[:n_val])

    train_sequences = [scaled_sequences[i] for i in range(len(scaled_sequences)) if i not in val_idx]
    val_sequences = [scaled_sequences[i] for i in range(len(scaled_sequences)) if i in val_idx]

    logger.info(f"Train plants: {len(train_sequences)}, Val plants: {len(val_sequences)}")
    return train_sequences, val_sequences, scaler, clean_plant_ids


# ─── Training Loop ────────────────────────────────────────────────────────────

def train_lstm():
    """Main training function."""
    logger.info("=" * 60)
    logger.info("  EnergyGuard — LSTM Anomaly Model Training")
    logger.info("=" * 60)

    data_path = os.path.join("..", "data", "raw", "cea_daily_generation_2019_2026.csv")
    gt_path = os.path.join("..", "data", "anomaly_ground_truth.json")

    # Load data
    train_seqs, val_seqs, scaler, clean_pids = load_and_prepare_data(data_path, gt_path)

    # Create datasets
    train_dataset = GenerationDataset(train_seqs, SEQ_LENGTH)
    val_dataset = GenerationDataset(val_seqs, SEQ_LENGTH)
    logger.info(f"Train windows: {len(train_dataset):,}, Val windows: {len(val_dataset):,}")

    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    # Model
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Device: {device}")
    model = LSTMAnomalyModel().to(device)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)

    # Save scaler
    os.makedirs("ml", exist_ok=True)
    with open("ml/lstm_scaler.pkl", "wb") as f:
        pickle.dump(scaler, f)
    logger.info("Saved scaler to ml/lstm_scaler.pkl")

    # Training with early stopping
    best_val_loss = float("inf")
    patience_counter = 0
    best_model_state = None
    train_losses = []
    val_losses = []

    for epoch in range(MAX_EPOCHS):
        # Train
        model.train()
        total_train_loss = 0.0
        n_train = 0
        for X, y in train_loader:
            X, y = X.to(device), y.to(device)
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_train_loss += loss.item() * len(y)
            n_train += len(y)
        avg_train_loss = total_train_loss / n_train

        # Validate
        model.eval()
        total_val_loss = 0.0
        n_val = 0
        with torch.no_grad():
            for X, y in val_loader:
                X, y = X.to(device), y.to(device)
                outputs = model(X)
                loss = criterion(outputs, y)
                total_val_loss += loss.item() * len(y)
                n_val += len(y)
        avg_val_loss = total_val_loss / n_val if n_val > 0 else float("inf")

        train_losses.append(avg_train_loss)
        val_losses.append(avg_val_loss)
        logger.info(
            f"Epoch [{epoch + 1}/{MAX_EPOCHS}] "
            f"Train Loss: {avg_train_loss:.6f}  Val Loss: {avg_val_loss:.6f}"
        )

        # Early stopping
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_model_state = model.state_dict().copy()
        else:
            patience_counter += 1
            if patience_counter >= PATIENCE:
                logger.info(f"Early stopping at epoch {epoch + 1} (patience={PATIENCE})")
                break

    # Restore best model
    if best_model_state is not None:
        model.load_state_dict(best_model_state)

    # Save model
    torch.save(model.state_dict(), "ml/lstm_anomaly_model.pt")
    logger.info("Saved model to ml/lstm_anomaly_model.pt")

    # Compute training set reconstruction error stats (for threshold calibration)
    # Re-evaluate per clean plant to get per-fuel-type thresholds
    model.eval()
    train_errors = []
    fuel_type_errors = {"Solar": [], "Wind": [], "Hydro": [], "Biomass": []}
    
    df = pd.read_csv(data_path)
    df["date"] = pd.to_datetime(df["date"])
    df["cuf"] = df["actual_generation"] / (df["capacity_mw"] * 24)
    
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
                
            x_tensor = torch.tensor(X, dtype=torch.float32).unsqueeze(2).to(device)
            # Batch process (2700 windows fits easily in memory)
            y_pred = model(x_tensor).cpu().numpy()
            errors = np.abs(y_pred - Y)
            
            fuel_type_errors[ft].extend(errors.tolist())
            train_errors.extend(errors.tolist())

    train_errors = np.array(train_errors)

    stats = {
        "train_error_mean": float(train_errors.mean()),
        "train_error_std": float(train_errors.std()),
        "train_error_p50": float(np.percentile(train_errors, 50)),
        "train_error_p90": float(np.percentile(train_errors, 90)),
        "train_error_p95": float(np.percentile(train_errors, 95)),
        "train_error_p99": float(np.percentile(train_errors, 99)),
        "best_val_loss": float(best_val_loss),
        "epochs_trained": len(train_losses),
        "train_plants": len(clean_pids),
        "seq_length": SEQ_LENGTH,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
    }
    
    # Add per-fuel-type P95 thresholds
    for ft, errs in fuel_type_errors.items():
        if len(errs) > 0:
            stats[f"train_error_p95_{ft}"] = float(np.percentile(errs, 95))
            logger.info(f"{ft} train P95 error: {stats[f'train_error_p95_{ft}']:.4f}")

    with open("ml/training_stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    logger.info(f"Saved training stats to ml/training_stats.json")
    logger.info(f"Training error — mean: {stats['train_error_mean']:.4f}, "
                f"P95: {stats['train_error_p95']:.4f}, P99: {stats['train_error_p99']:.4f}")


if __name__ == "__main__":
    train_lstm()
