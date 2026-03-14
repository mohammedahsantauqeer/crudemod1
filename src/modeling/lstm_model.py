from __future__ import annotations

import random

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


def set_random_seeds(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


class LSTMForecaster(nn.Module):
    def __init__(self, input_size, hidden_size_1=128, hidden_size_2=64, dropout=0.3):
        super().__init__()
        self.lstm1 = nn.LSTM(input_size, hidden_size_1, batch_first=True)
        self.dropout1 = nn.Dropout(dropout)
        self.lstm2 = nn.LSTM(hidden_size_1, hidden_size_2, batch_first=True)
        self.dropout2 = nn.Dropout(dropout)
        self.fc1 = nn.Linear(hidden_size_2, 32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32, 1)

    def forward(self, x):
        out, _ = self.lstm1(x)
        out = self.dropout1(out)
        out, _ = self.lstm2(out)
        out = self.dropout2(out[:, -1, :])
        out = self.relu(self.fc1(out))
        out = self.fc2(out)
        return out.squeeze(-1)


def _build_sequences(X, y, window_size):
    X_seq = []
    y_seq = []
    for i in range(window_size, len(X)):
        X_seq.append(X[i - window_size : i])
        y_seq.append(y[i])
    return np.asarray(X_seq, dtype=np.float32), np.asarray(y_seq, dtype=np.float32)


def prepare_lstm_data(X_train_scaled, y_train, X_val_scaled, y_val, window_size=60, batch_size=64):
    X_train_np = np.asarray(X_train_scaled, dtype=np.float32)
    y_train_np = np.asarray(y_train, dtype=np.float32)
    train_X, train_y = _build_sequences(X_train_np, y_train_np, window_size)
    X_val_context = np.concatenate([X_train_np[-window_size:], np.asarray(X_val_scaled, dtype=np.float32)], axis=0)
    y_val_context = np.concatenate([y_train_np[-window_size:], np.asarray(y_val, dtype=np.float32)], axis=0)
    val_X, val_y = _build_sequences(X_val_context, y_val_context, window_size)
    train_loader = DataLoader(TensorDataset(torch.from_numpy(train_X), torch.from_numpy(train_y)), batch_size=batch_size, shuffle=False)
    val_loader = DataLoader(TensorDataset(torch.from_numpy(val_X), torch.from_numpy(val_y)), batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def train_lstm(model, train_loader, val_loader, config, device):
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    criterion = nn.MSELoss()
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, factor=0.5, patience=5, min_lr=1e-6)
    best_state = None
    best_val = float("inf")
    history = []
    patience_counter = 0
    model.to(device)
    for epoch in range(config["epochs"]):
        model.train()
        train_losses = []
        for X_batch, y_batch in train_loader:
            X_batch = X_batch.to(device)
            y_batch = y_batch.to(device)
            optimizer.zero_grad()
            pred = model(X_batch)
            loss = criterion(pred, y_batch)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            train_losses.append(float(loss.item()))
        model.eval()
        val_losses = []
        with torch.no_grad():
            for X_batch, y_batch in val_loader:
                X_batch = X_batch.to(device)
                y_batch = y_batch.to(device)
                pred = model(X_batch)
                val_losses.append(float(criterion(pred, y_batch).item()))
        train_loss = float(np.mean(train_losses)) if train_losses else float("nan")
        val_loss = float(np.mean(val_losses)) if val_losses else float("nan")
        history.append({"epoch": epoch + 1, "train_loss": train_loss, "val_loss": val_loss})
        scheduler.step(val_loss)
        if val_loss < best_val:
            best_val = val_loss
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            patience_counter = 0
        else:
            patience_counter += 1
        if patience_counter >= config["patience"]:
            break
    if best_state is not None:
        model.load_state_dict(best_state)
    return model, history


def predict_lstm(model, data_loader, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for X_batch, _ in data_loader:
            X_batch = X_batch.to(device)
            preds.extend(model(X_batch).detach().cpu().numpy().tolist())
    return np.asarray(preds, dtype=float)