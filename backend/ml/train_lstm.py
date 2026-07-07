import os
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

class GenerationDataset(Dataset):
    def __init__(self, data, seq_length):
        self.data = data
        self.seq_length = seq_length

    def __len__(self):
        return len(self.data) - self.seq_length

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_length]
        y = self.data[idx + self.seq_length]
        return torch.tensor(x, dtype=torch.float32).unsqueeze(1), torch.tensor(y, dtype=torch.float32)

class LSTMAnomalyModel(nn.Module):
    def __init__(self, hidden_size=128, num_layers=2, dropout=0.2):
        super().__init__()
        self.lstm = nn.LSTM(input_size=1, hidden_size=hidden_size, num_layers=num_layers, 
                            batch_first=True, dropout=dropout)
        self.fc = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        out = self.fc(out[:, -1, :])
        return out.squeeze(1)

def train_lstm():
    print("Loading data...")
    data_path = '../data/raw/cea_daily_generation_2019_2026.csv'
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data not found at {data_path}")

    df = pd.read_csv(data_path)
    
    # Preprocess
    print("Preprocessing...")
    scaler = StandardScaler()
    
    # Train only on legitimate plant sequences. We assume all plants in the dataset 
    # are 'normal' for the Isolation Forest framing (unsupervised anomaly detection).
    # We train the LSTM to predict the next day's generation. High reconstruction 
    # error during inference will be flagged as an anomaly.
    
    values = df['actual_generation'].values.reshape(-1, 1)
    scaled_values = scaler.fit_transform(values).flatten()

    # Save scaler
    os.makedirs('ml', exist_ok=True)
    with open('ml/lstm_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print("Saved scaler to ml/lstm_scaler.pkl")

    seq_length = 30
    dataset = GenerationDataset(scaled_values, seq_length)
    dataloader = DataLoader(dataset, batch_size=64, shuffle=True)

    model = LSTMAnomalyModel(hidden_size=128, num_layers=2, dropout=0.2)
    criterion = nn.MSELoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

    epochs = 5
    print("Training model...")
    for epoch in range(epochs):
        model.train()
        total_loss = 0
        for i, (X, y) in enumerate(dataloader):
            optimizer.zero_grad()
            outputs = model(X)
            loss = criterion(outputs, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
        
        avg_loss = total_loss / len(dataloader)
        print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")

    torch.save(model.state_dict(), 'ml/lstm_anomaly_model.pt')
    print("Saved model to ml/lstm_anomaly_model.pt")

if __name__ == '__main__':
    train_lstm()
