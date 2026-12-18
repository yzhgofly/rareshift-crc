"""GPU-accelerated Deep Time-Series Architectures (PyTorch) for Colab Pro L4 / A100.

Architectures:
  1. PatchTSTClassifier:   Patched Temporal Transformer (Nie et al., 2023 style) for multivariate sequences
  2. ModernTCNClassifier:  Multi-scale Depthwise-Separable Dilated Temporal ConvNet with residual SE blocks
  3. BiGRUAttnClassifier:  Bidirectional GRU with temporal additive attention pooling

All models train strictly on chronological past splits with AMP mixed precision, damped positive weighting,
cosine annealing, early stopping on past validation PR-AUC, and post-hoc Platt calibration on the past
inner validation split (ZERO leakage into calibration or test sets).
"""

from __future__ import annotations

import math
from typing import Dict, Tuple

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


class PatchTSTClassifier(nn.Module):
    """Multivariate Patched Temporal Transformer for rare-event classification."""

    def __init__(
        self,
        in_features: int,
        seq_len: int,
        patch_len: int = 4,
        stride: int = 2,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 2,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.patch_len = min(patch_len, seq_len)
        self.stride = max(1, min(stride, self.patch_len))
        self.n_patches = max(1, (seq_len - self.patch_len) // self.stride + 1)

        self.patch_proj = nn.Linear(in_features * self.patch_len, d_model)
        self.pos_emb = nn.Parameter(torch.randn(1, self.n_patches, d_model) * 0.02)
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 2,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.head = nn.Sequential(
            nn.LayerNorm(d_model),
            nn.Dropout(dropout),
            nn.Linear(d_model, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F)
        patches = x.unfold(dimension=1, size=self.patch_len, step=self.stride)  # (B, P, F, patch_len)
        B, P, F, PL = patches.shape
        tokens = self.patch_proj(patches.reshape(B, P, F * PL)) + self.pos_emb[:, :P, :]
        h = self.encoder(tokens)
        pooled = 0.5 * h.mean(dim=1) + 0.5 * h[:, -1, :]
        return self.head(pooled).squeeze(-1)


class _TCNBlock(nn.Module):
    def __init__(self, channels: int, kernel_size: int = 3, dilation: int = 1, dropout: float = 0.15):
        super().__init__()
        pad = (kernel_size - 1) * dilation
        self.pad = pad
        self.dw = nn.Conv1d(channels, channels, kernel_size, dilation=dilation, groups=channels)
        self.pw1 = nn.Conv1d(channels, channels * 2, kernel_size=1)
        self.act = nn.GELU()
        self.drop = nn.Dropout(dropout)
        self.pw2 = nn.Conv1d(channels * 2, channels, kernel_size=1)
        self.norm = nn.BatchNorm1d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Strictly causal left padding
        h = nn.functional.pad(x, (self.pad, 0))
        h = self.dw(h)
        h = self.pw2(self.drop(self.act(self.pw1(h))))
        return self.norm(x + h)


class ModernTCNClassifier(nn.Module):
    """Causal Multi-Scale Depthwise-Separable Temporal ConvNet."""

    def __init__(self, in_features: int, hidden: int = 96, dropout: float = 0.15):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(in_features, hidden, kernel_size=1), nn.BatchNorm1d(hidden), nn.GELU())
        self.blocks = nn.Sequential(
            _TCNBlock(hidden, kernel_size=3, dilation=1, dropout=dropout),
            _TCNBlock(hidden, kernel_size=3, dilation=2, dropout=dropout),
            _TCNBlock(hidden, kernel_size=3, dilation=4, dropout=dropout),
        )
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, L, F) -> (B, F, L)
        h = self.blocks(self.stem(x.transpose(1, 2)))
        feat = torch.cat([h.mean(dim=-1), h[:, :, -1]], dim=-1)
        return self.head(feat).squeeze(-1)


class BiGRUAttnClassifier(nn.Module):
    """Bidirectional GRU with additive temporal attention pooling."""

    def __init__(self, in_features: int, hidden: int = 64, num_layers: int = 2, dropout: float = 0.15):
        super().__init__()
        self.gru = nn.GRU(
            input_size=in_features,
            hidden_size=hidden,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.attn = nn.Sequential(nn.Linear(hidden * 2, hidden), nn.Tanh(), nn.Linear(hidden, 1))
        self.head = nn.Sequential(
            nn.LayerNorm(hidden * 2),
            nn.Dropout(dropout),
            nn.Linear(hidden * 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h, _ = self.gru(x)  # (B, L, 2H)
        w = torch.softmax(self.attn(h), dim=1)
        ctx = torch.sum(w * h, dim=1)
        return self.head(ctx).squeeze(-1)


def _set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _predict_logits(model: nn.Module, X_seq: np.ndarray, device: torch.device, batch_size: int = 512) -> np.ndarray:
    model.eval()
    preds = []
    with torch.no_grad():
        for i in range(0, len(X_seq), batch_size):
            xb = torch.from_numpy(X_seq[i : i + batch_size]).to(device, non_blocking=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(xb)
            preds.append(logits.float().cpu().numpy())
    return np.concatenate(preds, axis=0)


def train_deep_ts_model(
    arch: str,
    X_seq_train: np.ndarray,
    y_train: np.ndarray,
    X_seq_cal: np.ndarray,
    X_seq_test: np.ndarray,
    seed: int = 42,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    patience: int = 6,
) -> Tuple[np.ndarray, np.ndarray]:
    """Train a deep time-series model strictly on past train split with inner chronological early stopping & Platt calibration."""
    _set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    n_fit = int(0.80 * len(y_train))
    if np.sum(y_train[n_fit:]) < 3 or np.sum(y_train[:n_fit]) < 3:
        n_fit = int(0.75 * len(y_train))
    X_fit, y_fit = X_seq_train[:n_fit], y_train[:n_fit]
    X_val, y_val = X_seq_train[n_fit:], y_train[n_fit:]

    seq_len, in_f = X_fit.shape[1], X_fit.shape[2]
    if arch == "PatchTST":
        model: nn.Module = PatchTSTClassifier(in_features=in_f, seq_len=seq_len)
    elif arch == "ModernTCN":
        model = ModernTCNClassifier(in_features=in_f)
    elif arch == "BiGRU-Attn":
        model = BiGRUAttnClassifier(in_features=in_f)
    else:
        raise ValueError(f"Unknown deep architecture: {arch}")
    model = model.to(device)

    n_pos = max(int(np.sum(y_fit == 1)), 1)
    n_neg = max(int(np.sum(y_fit == 0)), 1)
    pw = torch.tensor([min(20.0, math.sqrt(n_neg / n_pos))], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pw)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    scaler = torch.amp.GradScaler(enabled=(device.type == "cuda"))

    ds = TensorDataset(torch.from_numpy(X_fit), torch.from_numpy(y_fit.astype(np.float32)))
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False, pin_memory=(device.type == "cuda"))

    best_score = -1.0
    best_state = None
    no_imp = 0
    has_val_both = (np.sum(y_val == 1) >= 2) and (np.sum(y_val == 0) >= 2)

    for _ in range(epochs):
        model.train()
        for xb, yb in loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, enabled=(device.type == "cuda")):
                logits = model(xb)
                loss = criterion(logits, yb)
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            scaler.step(optimizer)
            scaler.update()
        scheduler.step()

        val_logits = _predict_logits(model, X_val, device)
        val_probs = 1.0 / (1.0 + np.exp(-np.clip(val_logits, -30, 30)))
        score = float(average_precision_score(y_val, val_probs)) if has_val_both else -float(np.mean((val_probs - y_val) ** 2))
        if score > best_score + 1e-4:
            best_score = score
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_imp = 0
        else:
            no_imp += 1
            if no_imp >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)

    val_logits = _predict_logits(model, X_val, device)
    cal_logits = _predict_logits(model, X_seq_cal, device)
    test_logits = _predict_logits(model, X_seq_test, device)

    # Platt calibration on past inner val split
    if has_val_both:
        platt = LogisticRegression(C=1.0, max_iter=500)
        platt.fit(val_logits.reshape(-1, 1), y_val)
        p_cal = platt.predict_proba(cal_logits.reshape(-1, 1))[:, 1]
        p_test = platt.predict_proba(test_logits.reshape(-1, 1))[:, 1]
    else:
        p_cal = 1.0 / (1.0 + np.exp(-np.clip(cal_logits, -30, 30)))
        p_test = 1.0 / (1.0 + np.exp(-np.clip(test_logits, -30, 30)))

    return p_cal.astype(np.float64), p_test.astype(np.float64)
