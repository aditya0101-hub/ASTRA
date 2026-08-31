"""
ml/models.py
============
Model definitions and training functions for:
  1. GradientBoostingRegressor (fast, works on flat features, no GPU needed)
  2. PilotLSTM (sequence model, learns temporal patterns, needs PyTorch)

Both models output a skill score in range [0, 1].
Multiply by 100 to get a 0-100 point score.
"""

import numpy as np
import joblib
import os
from typing import Tuple, Optional, List
from pathlib import Path

from sklearn.ensemble import GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error

from config.settings import (
    ML_MODEL_PATH, ML_SCALER_PATH,
    ML_HIDDEN_SIZE, ML_NUM_LAYERS, ML_SEQUENCE_LENGTH,
    ML_ALL_FEATURES,
)


# ══════════════════════════════════════════════════════════════════════════════
#  OPTION 1 — Gradient Boosted Trees  (recommended starting point)
#  No GPU required. Trains in minutes on a laptop CPU.
# ══════════════════════════════════════════════════════════════════════════════

def train_gbt(X: np.ndarray, y: np.ndarray,
              model_path: str = str(ML_MODEL_PATH),
              scaler_path: str = str(ML_SCALER_PATH),
              test_size: float = 0.2,
              n_estimators: int = 200,
              max_depth: int = 5,
              learning_rate: float = 0.05) -> dict:
    """
    Train a Gradient Boosted Trees regressor on flat feature vectors.

    Parameters
    ----------
    X           : (n_samples, n_features) float32 array
    y           : (n_samples,) float32 array, values 0–1
    model_path  : where to save the trained model
    scaler_path : where to save the StandardScaler

    Returns
    -------
    dict with keys: r2, mae, feature_importances
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42)

    scaler   = StandardScaler()
    X_tr_s   = scaler.fit_transform(X_train)
    X_te_s   = scaler.transform(X_test)

    model = GradientBoostingRegressor(
        n_estimators  = n_estimators,
        max_depth     = max_depth,
        learning_rate = learning_rate,
        subsample     = 0.8,
        random_state  = 42,
    )
    print(f"Training GBT on {len(X_train):,} samples...")
    model.fit(X_tr_s, y_train)

    y_pred = model.predict(X_te_s)
    r2     = r2_score(y_test, y_pred)
    mae    = mean_absolute_error(y_test, y_pred) * 100   # in score points

    print(f"Test R²: {r2:.3f}   MAE: {mae:.1f} pts")

    # Feature importance table
    importances = sorted(
        zip(ML_ALL_FEATURES, model.feature_importances_),
        key=lambda x: x[1], reverse=True
    )
    print("\nTop 10 most predictive features:")
    for name, imp in importances[:10]:
        print(f"  {name:30s}  {imp:.4f}")

    Path(model_path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model,  model_path)
    joblib.dump(scaler, scaler_path)
    print(f"\nSaved model  → {model_path}")
    print(f"Saved scaler → {scaler_path}")

    return {
        "r2":                  r2,
        "mae_pts":             mae,
        "feature_importances": importances,
    }


def predict_gbt(X: np.ndarray,
                model_path:  str = str(ML_MODEL_PATH),
                scaler_path: str = str(ML_SCALER_PATH)) -> np.ndarray:
    """
    Run inference with a trained GBT model.

    Parameters
    ----------
    X : (n_samples, n_features) float32 array

    Returns
    -------
    np.ndarray of scores in range [0, 1]
    """
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            f"No trained model found at {model_path}. "
            "Run train_gbt() first."
        )
    model  = joblib.load(model_path)
    scaler = joblib.load(scaler_path)
    X_s    = scaler.transform(X)
    preds  = model.predict(X_s)
    return np.clip(preds, 0.0, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
#  OPTION 2 — LSTM  (more accurate, requires PyTorch)
#  pip install torch
# ══════════════════════════════════════════════════════════════════════════════

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    _TORCH_OK = True
except ImportError:
    _TORCH_OK = False


class PilotLSTM(nn.Module if _TORCH_OK else object):
    """
    LSTM-based pilot skill regressor.
    Input:  (batch, seq_len, n_features)
    Output: (batch, 1) — skill score 0-1
    """

    def __init__(self, input_size: int = len(ML_ALL_FEATURES),
                 hidden_size: int = ML_HIDDEN_SIZE,
                 num_layers:  int = ML_NUM_LAYERS):
        if not _TORCH_OK:
            raise ImportError(
                "PyTorch is not installed. "
                "Run: pip install torch torchvision torchaudio"
            )
        super().__init__()
        self.lstm = nn.LSTM(
            input_size, hidden_size, num_layers,
            batch_first=True, dropout=0.2
        )
        self.fc   = nn.Linear(hidden_size, 1)

    def forward(self, x):
        out, _ = self.lstm(x)
        return torch.sigmoid(self.fc(out[:, -1, :]))


def train_lstm(X: np.ndarray, y: np.ndarray,
               epochs: int = 30,
               batch_size: int = 32,
               lr: float = 1e-3,
               model_save_path: str = "models/pilot_lstm.pt") -> dict:
    """
    Train the PilotLSTM model.

    Parameters
    ----------
    X : (n_sequences, seq_len, n_features) float32
    y : (n_sequences,) float32, values 0–1

    Returns
    -------
    dict with key: train_losses (list of per-epoch mean loss)
    """
    if not _TORCH_OK:
        raise ImportError("PyTorch required for LSTM training.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training LSTM on {device}  "
          f"(sequences: {len(X):,}  features: {X.shape[2]})")

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32).unsqueeze(1)

    split     = int(0.8 * len(X_t))
    train_ds  = TensorDataset(X_t[:split], y_t[:split])
    test_ds   = TensorDataset(X_t[split:], y_t[split:])
    train_dl  = DataLoader(train_ds, batch_size=batch_size, shuffle=True)

    model     = PilotLSTM(input_size=X.shape[2]).to(device)
    optimiser = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    losses = []
    for epoch in range(epochs):
        model.train()
        epoch_loss = 0.0
        for xb, yb in train_dl:
            xb, yb = xb.to(device), yb.to(device)
            optimiser.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimiser.step()
            epoch_loss += loss.item()
        avg = epoch_loss / len(train_dl)
        losses.append(avg)
        if (epoch + 1) % 5 == 0:
            print(f"  Epoch {epoch+1:3d}/{epochs}  loss={avg:.4f}")

    # Test MAE
    model.eval()
    with torch.no_grad():
        Xt, yt = test_ds.tensors
        preds  = model(Xt.to(device)).cpu().numpy().flatten()
        mae    = np.mean(np.abs(preds - yt.numpy().flatten())) * 100
    print(f"\nTest MAE: {mae:.1f} pts")

    Path(model_save_path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_save_path)
    print(f"Saved LSTM → {model_save_path}")

    return {"train_losses": losses, "test_mae_pts": mae}


def predict_lstm(X: np.ndarray,
                 model_path: str = "models/pilot_lstm.pt") -> np.ndarray:
    """
    LSTM inference.

    Parameters
    ----------
    X : (n_sequences, seq_len, n_features) float32

    Returns
    -------
    np.ndarray of scores in range [0, 1]
    """
    if not _TORCH_OK:
        raise ImportError("PyTorch required for LSTM inference.")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(f"No LSTM model at {model_path}.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model  = PilotLSTM(input_size=X.shape[2]).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()

    X_t = torch.tensor(X, dtype=torch.float32).to(device)
    with torch.no_grad():
        preds = model(X_t).cpu().numpy().flatten()
    return np.clip(preds, 0.0, 1.0)
