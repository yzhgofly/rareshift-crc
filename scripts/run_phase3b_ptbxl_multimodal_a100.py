"""Phase 3B Cloud A100 Multimodal Fusion Runner: PTB-XL 12-Lead Raw 100Hz ECG + Clinical Tabular.

Downloads the official PhysioNet CC-BY 4.0 PTB-XL 1.0.3 dataset (100Hz 12-lead ECG waveforms,
N=21,799 chronological recordings ordered strictly by recording_date, identical target & 50/20/30
split to `load_ptbxl_clinical`), trains 5 seeds each of:
  1. `ECG-ResNet1D-SE` (Raw 12-lead 100Hz waveform encoder with Squeeze-and-Excitation attention)
  2. `ECG-Inception1D` (Multi-scale 1D InceptionTime waveform encoder)
  3. `MM-GatedFusion`  (End-to-end Cross-Modal FiLM/Gated Fusion of 12-lead ECG + clinical tabular)
  4. `Clinical-TabMLP` (Tabular-only neural baseline on identical split for clean ablation)
  5. `MM-CalibratedFusion` (Calibrated log-odds fusion combining Multimodal Deep + Clinical GBDTs)

Then evaluates all 14 conformal/risk controllers under operational delay, delay sweep, and
stochastic time-varying delay to quantify the joint gain of Multimodal Fusion + DARC-PID.
"""

from __future__ import annotations

import ast
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rareshift.controllers import build_default_controllers
from rareshift.datasets import load_ptbxl_clinical
from rareshift.leakage import make_chronological_split
from rareshift.metrics import (
    evaluate_controller_trajectory,
    evaluate_probabilistic_predictions,
)
from rareshift.models_tabular import train_tabular_zoo

SEEDS = [42, 101, 202, 303, 404]


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def ensure_ptbxl_waveforms(cache_dir: Path) -> Tuple[np.ndarray, pd.DataFrame]:
    """Download PTB-XL 1.0.3 100Hz 12-lead ECG waveforms and load aligned to chronological order.

    Returns:
        X_ecg: float16/float32 array of shape (N, 12, 1000) strictly aligned with `load_ptbxl_clinical`.
        df: chronologically sorted ptbxl_database DataFrame.
    """
    cache_dir.mkdir(parents=True, exist_ok=True)
    npy_cache = cache_dir / "ptbxl_100hz_chronological_f16.npy"
    db_path = cache_dir / "ptbxl_database.csv"
    if not db_path.exists():
        load_ptbxl_clinical(cache_dir)

    df = pd.read_csv(db_path)
    df["rec_dt"] = pd.to_datetime(df["recording_date"], errors="coerce")
    df = df.dropna(subset=["rec_dt"]).sort_values(["rec_dt", "ecg_id"]).reset_index(drop=True)

    if npy_cache.exists():
        print(f"[ptbxl-mm] Loading cached waveforms from {npy_cache}", flush=True)
        return np.load(npy_cache), df

    rec_dir = cache_dir / "ptbxl_records100"
    zip_path = cache_dir / "ptbxl_1.0.3.zip"

    # Check if records100 already extracted
    sample_file = rec_dir / (df["filename_lr"].iloc[0] + ".dat")
    if not sample_file.exists():
        if not zip_path.exists() or zip_path.stat().st_size < 1_000_000_000:
            url = (
                "https://physionet.org/static/published-projects/ptb-xl/"
                "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3.zip"
            )
            print(f"[ptbxl-mm] Downloading PTB-XL 1.0.3 archive from PhysioNet (~1.8GB)...", flush=True)
            t_dl = time.time()
            req = urllib.request.Request(url, headers={"User-Agent": "RareShift-CRC/0.1"})
            with urllib.request.urlopen(req, timeout=600) as resp, open(zip_path, "wb") as f:
                downloaded = 0
                last_log = time.time()
                while True:
                    chunk = resp.read(4 * 1024 * 1024)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
                    if time.time() - last_log > 15:
                        print(f"  downloaded {downloaded / 1e6:.1f} MB ({time.time()-t_dl:.0f}s)...", flush=True)
                        last_log = time.time()
            print(f"[ptbxl-mm] Download complete: {zip_path.stat().st_size / 1e6:.1f} MB in {time.time()-t_dl:.1f}s", flush=True)

        print("[ptbxl-mm] Extracting records100/ only (skipping 500Hz to save RAM/disk)...", flush=True)
        t_ex = time.time()
        rec_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(zip_path, "r") as zf:
            members = [m for m in zf.namelist() if "/records100/" in m and (m.endswith(".dat") or m.endswith(".hea"))]
            # Strip top-level prefix up to records100/
            for idx, m in enumerate(members):
                pos = m.index("records100/")
                rel = m[pos:]
                target = rec_dir / rel
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(m) as src, open(target, "wb") as dst:
                    dst.write(src.read())
                if (idx + 1) % 10000 == 0:
                    print(f"  extracted {idx+1}/{len(members)} files...", flush=True)
        print(f"[ptbxl-mm] Extracted {len(members)} files in {time.time()-t_ex:.1f}s", flush=True)
        # Remove huge zip after extracting records100 to save disk
        try:
            zip_path.unlink()
        except OSError:
            pass

    # Fast exact WFDB reader (falls back to direct int16 .dat + .hea gain parsing if wfdb unavailable)
    try:
        import wfdb  # type: ignore

        def _read_one(rel_path: str) -> np.ndarray:
            sig, _ = wfdb.rdsamp(str(rec_dir / rel_path))
            # sig: (1000, 12) -> transpose to (12, 1000)
            if sig.shape[0] < 1000:
                pad = np.zeros((1000 - sig.shape[0], 12), dtype=np.float32)
                sig = np.vstack([sig, pad])
            elif sig.shape[0] > 1000:
                sig = sig[:1000]
            return np.nan_to_num(sig.T, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float16)

    except ImportError:

        def _read_one(rel_path: str) -> np.ndarray:
            dat_p = rec_dir / (rel_path + ".dat")
            raw = np.fromfile(dat_p, dtype=np.int16)
            if raw.size < 12000:
                raw = np.pad(raw, (0, 12000 - raw.size))
            sig = raw[:12000].reshape(1000, 12).astype(np.float32) / 1000.0
            return sig.T.astype(np.float16)

    print(f"[ptbxl-mm] Loading {len(df)} 12-lead 100Hz waveforms into memory...", flush=True)
    t_ld = time.time()
    rel_paths = df["filename_lr"].tolist()
    with ThreadPoolExecutor(max_workers=8) as ex:
        arrs = list(ex.map(_read_one, rel_paths))
    X_ecg = np.stack(arrs, axis=0)  # (21799, 12, 1000) float16 (~523 MB)
    np.save(npy_cache, X_ecg)
    print(f"[ptbxl-mm] Loaded X_ecg shape={X_ecg.shape} dtype={X_ecg.dtype} in {time.time()-t_ld:.1f}s", flush=True)
    return X_ecg, df


class SEBlock1D(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        mid = max(channels // reduction, 8)
        self.fc = nn.Sequential(
            nn.Linear(channels, mid),
            nn.GELU(),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=-1)
        w = self.fc(w).unsqueeze(-1)
        return x * w


class ResBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 7, stride: int = 2, dropout: float = 0.15):
        super().__init__()
        pad = kernel // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel, stride=1, padding=pad, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.drop = nn.Dropout(dropout)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        h = self.se(h)
        return F.gelu(h + self.shortcut(x))


class ECGResNet1DSE(nn.Module):
    """12-Lead Raw ECG 1D Residual Network with Squeeze-and-Excitation Attention."""

    def __init__(self, in_leads: int = 12, d_emb: int = 256):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, 64, kernel_size=15, stride=2, padding=7, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.layer1 = ResBlock1D(64, 64, kernel=7, stride=2)
        self.layer2 = ResBlock1D(64, 128, kernel=7, stride=2)
        self.layer3 = ResBlock1D(128, 192, kernel=5, stride=2)
        self.layer4 = ResBlock1D(192, d_emb, kernel=5, stride=2)
        self.head = nn.Sequential(
            nn.LayerNorm(d_emb * 2),
            nn.Dropout(0.25),
            nn.Linear(d_emb * 2, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def encode(self, x_ecg: torch.Tensor) -> torch.Tensor:
        h = self.stem(x_ecg)
        h = self.layer1(h)
        h = self.layer2(h)
        h = self.layer3(h)
        h = self.layer4(h)
        # Dual global pooling (avg + max captures both baseline morphology and acute ST/Q-wave spikes)
        return torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)  # (B, 2*d_emb)

    def forward(self, x_ecg: torch.Tensor, x_tab: torch.Tensor | None = None) -> torch.Tensor:
        return self.head(self.encode(x_ecg)).squeeze(-1)


class InceptionBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, bottleneck: int = 32):
        super().__init__()
        self.bn_in = nn.Conv1d(in_ch, bottleneck, kernel_size=1, bias=False)
        c_branch = out_ch // 4
        self.b1 = nn.Conv1d(bottleneck, c_branch, kernel_size=5, padding=2, bias=False)
        self.b2 = nn.Conv1d(bottleneck, c_branch, kernel_size=11, padding=5, bias=False)
        self.b3 = nn.Conv1d(bottleneck, c_branch, kernel_size=21, padding=10, bias=False)
        self.b4 = nn.Sequential(
            nn.MaxPool1d(kernel_size=3, stride=1, padding=1),
            nn.Conv1d(in_ch, out_ch - 3 * c_branch, kernel_size=1, bias=False),
        )
        self.bn = nn.BatchNorm1d(out_ch)
        self.se = SEBlock1D(out_ch)
        self.shortcut = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, kernel_size=1, bias=False), nn.BatchNorm1d(out_ch))
            if in_ch != out_ch
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        z = self.bn_in(x)
        h = torch.cat([self.b1(z), self.b2(z), self.b3(z), self.b4(x)], dim=1)
        h = self.se(self.bn(h))
        return F.gelu(h + self.shortcut(x))


class ECGInception1D(nn.Module):
    """Multi-Scale 1D InceptionTime Network for Raw 12-Lead ECG."""

    def __init__(self, in_leads: int = 12):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(in_leads, 64, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.GELU(),
        )
        self.b1 = InceptionBlock1D(64, 128)
        self.p1 = nn.MaxPool1d(2)
        self.b2 = InceptionBlock1D(128, 192)
        self.p2 = nn.MaxPool1d(2)
        self.b3 = InceptionBlock1D(192, 256)
        self.p3 = nn.MaxPool1d(2)
        self.b4 = InceptionBlock1D(256, 256)
        self.head = nn.Sequential(
            nn.LayerNorm(512),
            nn.Dropout(0.25),
            nn.Linear(512, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x_ecg: torch.Tensor, x_tab: torch.Tensor | None = None) -> torch.Tensor:
        h = self.stem(x_ecg)
        h = self.p1(self.b1(h))
        h = self.p2(self.b2(h))
        h = self.p3(self.b3(h))
        h = self.b4(h)
        emb = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return self.head(emb).squeeze(-1)


class MultimodalGatedECGFusion(nn.Module):
    """Cross-Modal FiLM + Gated Multimodal Fusion of Raw 12-Lead ECG & Clinical Tabular Metadata."""

    def __init__(self, in_leads: int = 12, d_tab: int = 29, d_emb: int = 256):
        super().__init__()
        self.ecg_encoder = ECGResNet1DSE(in_leads=in_leads, d_emb=d_emb)
        d_ecg = d_emb * 2  # 512
        self.tab_encoder = nn.Sequential(
            nn.Linear(d_tab, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
        )
        # Cross-modal FiLM modulation: clinical metadata modulates waveform representation
        self.film_gamma = nn.Linear(128, d_ecg)
        self.film_beta = nn.Linear(128, d_ecg)
        # Learnable multimodal attention gate
        self.gate = nn.Sequential(
            nn.Linear(d_ecg + 128, 128),
            nn.GELU(),
            nn.Linear(128, 2),
            nn.Softmax(dim=-1),
        )
        self.ecg_proj = nn.Sequential(nn.Linear(d_ecg, 192), nn.LayerNorm(192), nn.GELU())
        self.tab_proj = nn.Sequential(nn.Linear(128, 192), nn.LayerNorm(192), nn.GELU())
        self.classifier = nn.Sequential(
            nn.Dropout(0.25),
            nn.Linear(192 * 2 + 128, 128),
            nn.GELU(),
            nn.Linear(128, 1),
        )

    def forward(self, x_ecg: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        h_ecg = self.ecg_encoder.encode(x_ecg)  # (B, 512)
        h_tab = self.tab_encoder(x_tab)         # (B, 128)
        # FiLM conditioning
        gamma = 1.0 + 0.25 * torch.tanh(self.film_gamma(h_tab))
        beta = 0.25 * torch.tanh(self.film_beta(h_tab))
        h_ecg_mod = h_ecg * gamma + beta

        w = self.gate(torch.cat([h_ecg_mod, h_tab], dim=-1))  # (B, 2)
        p_ecg = self.ecg_proj(h_ecg_mod) * w[:, 0:1]
        p_tab = self.tab_proj(h_tab) * w[:, 1:2]
        fused = torch.cat([p_ecg, p_tab, h_tab], dim=-1)
        return self.classifier(fused).squeeze(-1)


class ClinicalTabMLP(nn.Module):
    """Tabular-only clinical neural baseline for clean unimodal vs. multimodal ablation."""

    def __init__(self, d_tab: int = 29):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_tab, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.25),
            nn.Linear(128, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.20),
            nn.Linear(128, 1),
        )

    def forward(self, x_ecg: torch.Tensor, x_tab: torch.Tensor) -> torch.Tensor:
        return self.net(x_tab).squeeze(-1)


def _platt_calibrate(logits_cal: np.ndarray, y_cal: np.ndarray, logits_test: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    lr = LogisticRegression(C=1.0, max_iter=500)
    lr.fit(logits_cal.reshape(-1, 1), y_cal)
    p_cal = np.clip(lr.predict_proba(logits_cal.reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
    p_te = np.clip(lr.predict_proba(logits_test.reshape(-1, 1))[:, 1], 1e-6, 1.0 - 1e-6)
    return p_cal, p_te


def train_one_model(
    arch: str,
    X_ecg_tr: np.ndarray,
    X_tab_tr: np.ndarray,
    y_tr: np.ndarray,
    X_ecg_ca: np.ndarray,
    X_tab_ca: np.ndarray,
    y_ca: np.ndarray,
    X_ecg_te: np.ndarray,
    X_tab_te: np.ndarray,
    seed: int,
    epochs: int = 24,
    batch_size: int = 128,
) -> Tuple[np.ndarray, np.ndarray]:
    set_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    if arch == "ECG-ResNet1D-SE":
        model: nn.Module = ECGResNet1DSE(in_leads=12, d_emb=256).to(device)
    elif arch == "ECG-Inception1D":
        model = ECGInception1D(in_leads=12).to(device)
    elif arch == "MM-GatedFusion":
        model = MultimodalGatedECGFusion(in_leads=12, d_tab=X_tab_tr.shape[1], d_emb=256).to(device)
    elif arch == "Clinical-TabMLP":
        model = ClinicalTabMLP(d_tab=X_tab_tr.shape[1]).to(device)
    else:
        raise ValueError(f"Unknown arch: {arch}")

    # Hold out chronological last 15% of TRAIN for early-stopping checkpoint selection (zero cal/test leakage!)
    n_tr = len(y_tr)
    n_fit = int(0.85 * n_tr)
    ds_fit = TensorDataset(
        torch.from_numpy(X_ecg_tr[:n_fit]),
        torch.from_numpy(X_tab_tr[:n_fit]),
        torch.from_numpy(y_tr[:n_fit].astype(np.float32)),
    )
    ds_val = TensorDataset(
        torch.from_numpy(X_ecg_tr[n_fit:]),
        torch.from_numpy(X_tab_tr[n_fit:]),
        torch.from_numpy(y_tr[n_fit:].astype(np.float32)),
    )
    loader_fit = DataLoader(ds_fit, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=True)
    loader_val = DataLoader(ds_val, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)

    pos_rate = float(np.clip(y_tr[:n_fit].mean(), 1e-4, 0.5))
    pos_weight = torch.tensor([min((1.0 - pos_rate) / pos_rate, 12.0)], device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    lr_init = 1.2e-3 if arch != "Clinical-TabMLP" else 2e-3
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr_init, weight_decay=2e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (use_amp and torch.cuda.is_bf16_supported()) else torch.float16
    scaler_amp = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    best_val_loss = float("inf")
    best_state = None

    for ep in range(epochs):
        model.train()
        for xb_ecg, xb_tab, yb in loader_fit:
            xb_ecg = xb_ecg.to(device, dtype=torch.float32, non_blocking=True)
            xb_tab = xb_tab.to(device, dtype=torch.float32, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            # Mild physiological waveform augmentation during training only (amplitude jitter + Gaussian noise)
            if arch != "Clinical-TabMLP":
                scale_j = 1.0 + 0.05 * torch.randn((xb_ecg.size(0), 1, 1), device=device)
                xb_ecg = xb_ecg * scale_j + 0.015 * torch.randn_like(xb_ecg)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                logits = model(xb_ecg, xb_tab)
                loss = criterion(logits, yb)
            if scaler_amp.is_enabled():
                scaler_amp.scale(loss).backward()
                scaler_amp.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                scaler_amp.step(optimizer)
                scaler_amp.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
        scheduler.step()

        model.eval()
        val_losses = []
        with torch.no_grad():
            for xb_ecg, xb_tab, yb in loader_val:
                xb_ecg = xb_ecg.to(device, dtype=torch.float32, non_blocking=True)
                xb_tab = xb_tab.to(device, dtype=torch.float32, non_blocking=True)
                yb = yb.to(device, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    val_losses.append(float(criterion(model(xb_ecg, xb_tab), yb).item()))
        vloss = float(np.mean(val_losses))
        if vloss < best_val_loss:
            best_val_loss = vloss
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    model.eval()

    def _predict_logits(X_e: np.ndarray, X_t: np.ndarray) -> np.ndarray:
        ds = TensorDataset(torch.from_numpy(X_e), torch.from_numpy(X_t))
        ld = DataLoader(ds, batch_size=256, shuffle=False, num_workers=2, pin_memory=True)
        out = []
        with torch.no_grad():
            for xb_ecg, xb_tab in ld:
                xb_ecg = xb_ecg.to(device, dtype=torch.float32, non_blocking=True)
                xb_tab = xb_tab.to(device, dtype=torch.float32, non_blocking=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    out.append(model(xb_ecg, xb_tab).float().cpu().numpy())
        return np.concatenate(out, axis=0)

    l_ca = _predict_logits(X_ecg_ca, X_tab_ca)
    l_te = _predict_logits(X_ecg_te, X_tab_te)
    return _platt_calibrate(l_ca, y_ca, l_te)


def main() -> None:
    t0 = time.time()
    out_dir = Path(os.environ.get("RARESHIFT_OUT", "./out_phase3b_mm"))
    cache_dir = Path(os.environ.get("RARESHIFT_CACHE", "./data_cache"))
    out_dir.mkdir(parents=True, exist_ok=True)
    epochs = int(os.environ.get("RARESHIFT_MM_EPOCHS", "22"))

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Phase 3B Multimodal PTB-XL (12-Lead Raw ECG + Clinical Tabular) on {dev_name} ===", flush=True)

    bundle = load_ptbxl_clinical(cache_dir)
    X_ecg_raw, _ = ensure_ptbxl_waveforms(cache_dir)
    assert len(X_ecg_raw) == len(bundle.y), f"Alignment mismatch: {len(X_ecg_raw)} vs {len(bundle.y)}"

    sp = make_chronological_split(len(bundle.y), train_frac=0.50, cal_frac=0.20)
    y_tr, y_ca, y_te = bundle.y[sp.train_idx], bundle.y[sp.cal_idx], bundle.y[sp.test_idx]

    # Strictly train-fitted tabular scaling
    tab_scaler = StandardScaler()
    X_tab_clean = np.nan_to_num(bundle.X_tab, nan=0.0, posinf=0.0, neginf=0.0)
    tab_scaler.fit(X_tab_clean[sp.train_idx])
    X_tab_sc = np.clip(tab_scaler.transform(X_tab_clean), -10.0, 10.0).astype(np.float32)

    # Strictly train-fitted per-lead ECG standardization (zero future leakage)
    ecg_tr_f32 = X_ecg_raw[sp.train_idx].astype(np.float32)
    lead_mean = ecg_tr_f32.mean(axis=(0, 2), keepdims=True)
    lead_std = ecg_tr_f32.std(axis=(0, 2), keepdims=True) + 1e-5
    del ecg_tr_f32

    X_ecg_sc = np.clip((X_ecg_raw.astype(np.float32) - lead_mean) / lead_std, -15.0, 15.0).astype(np.float16)
    del X_ecg_raw

    X_ecg_tr, X_ecg_ca, X_ecg_te = X_ecg_sc[sp.train_idx], X_ecg_sc[sp.cal_idx], X_ecg_sc[sp.test_idx]
    X_tab_tr, X_tab_ca, X_tab_te = X_tab_sc[sp.train_idx], X_tab_sc[sp.cal_idx], X_tab_sc[sp.test_idx]

    # 1. Also compute clean clinical Tabular GBDT zoo on exact same split for direct comparison + meta-fusion
    print("[ptbxl-mm] Training clinical tabular GBDT zoo for exact unimodal baseline...", flush=True)
    tab_zoo = train_tabular_zoo(
        X_train=X_tab_clean[sp.train_idx],
        y_train=y_tr,
        X_cal=X_tab_clean[sp.cal_idx],
        y_cal=y_ca,
        X_test=X_tab_clean[sp.test_idx],
        seed=42,
    )
    tab_metrics = {
        name: evaluate_probabilistic_predictions(y_te, res.test_probs)
        for name, res in tab_zoo.items()
    }
    p_tab_ca = tab_zoo["CalibratedFusion-Tab"].cal_probs
    p_tab_te = tab_zoo["CalibratedFusion-Tab"].test_probs
    print(
        f"  [Clinical-TabOnly] CalibratedFusion-Tab | AUROC={tab_metrics['CalibratedFusion-Tab']['auroc']:.4f} "
        f"| PR-AUC={tab_metrics['CalibratedFusion-Tab']['pr_auc']:.4f} | Brier={tab_metrics['CalibratedFusion-Tab']['brier']:.4f}",
        flush=True,
    )

    # 2. Train 5 seeds of each Raw-ECG and Multimodal architecture on A100
    archs = ["Clinical-TabMLP", "ECG-ResNet1D-SE", "ECG-Inception1D", "MM-GatedFusion"]
    save_dict: Dict[str, np.ndarray] = {
        "y_cal": y_ca,
        "y_test": y_te,
        "Clinical_GBDT_cal": p_tab_ca.astype(np.float32),
        "Clinical_GBDT_test": p_tab_te.astype(np.float32),
    }
    arch_summary: Dict[str, object] = {}

    for arch in archs:
        cal_list, te_list, met_list = [], [], []
        for seed in SEEDS:
            t_s = time.time()
            p_ca, p_te = train_one_model(
                arch=arch,
                X_ecg_tr=X_ecg_tr,
                X_tab_tr=X_tab_tr,
                y_tr=y_tr,
                X_ecg_ca=X_ecg_ca,
                X_tab_ca=X_tab_ca,
                y_ca=y_ca,
                X_ecg_te=X_ecg_te,
                X_tab_te=X_tab_te,
                seed=seed,
                epochs=epochs,
                batch_size=128,
            )
            cal_list.append(p_ca)
            te_list.append(p_te)
            m = evaluate_probabilistic_predictions(y_te, p_te)
            met_list.append(m)
            print(
                f"    [{arch:16s} seed={seed}] AUROC={m['auroc']:.4f} PR-AUC={m['pr_auc']:.4f} "
                f"Brier={m['brier']:.4f} ({time.time()-t_s:.1f}s)",
                flush=True,
            )

        safe = arch.replace("-", "_")
        cal_arr = np.stack(cal_list, axis=0).astype(np.float32)
        te_arr = np.stack(te_list, axis=0).astype(np.float32)
        save_dict[f"{safe}_cal"] = cal_arr
        save_dict[f"{safe}_test"] = te_arr

        # Multi-seed ensemble metrics
        ens_m = evaluate_probabilistic_predictions(y_te, te_arr.mean(axis=0))
        arch_summary[arch] = {
            "per_seed": {
                k: {"mean": float(np.mean([x[k] for x in met_list])), "std": float(np.std([x[k] for x in met_list]))}
                for k in ("auroc", "pr_auc", "brier", "ece")
            },
            "ensemble_5seed": ens_m,
        }
        print(
            f"  [SUMMARY {arch:16s}] 5-seed mean PR-AUC={arch_summary[arch]['per_seed']['pr_auc']['mean']:.4f}"
            f"±{arch_summary[arch]['per_seed']['pr_auc']['std']:.4f} | Ensemble AUROC={ens_m['auroc']:.4f}, PR-AUC={ens_m['pr_auc']:.4f}",
            flush=True,
        )

    # 3. Cross-Modal Calibrated Meta-Fusion (strictly fitted on calibration logits, zero test leakage)
    eps = 1e-6
    def _logit(p: np.ndarray) -> np.ndarray:
        p = np.clip(p, eps, 1.0 - eps)
        return np.log(p / (1.0 - p))

    p_res_ca = save_dict["ECG_ResNet1D_SE_cal"].mean(axis=0)
    p_res_te = save_dict["ECG_ResNet1D_SE_test"].mean(axis=0)
    p_inc_ca = save_dict["ECG_Inception1D_cal"].mean(axis=0)
    p_inc_te = save_dict["ECG_Inception1D_test"].mean(axis=0)
    p_mm_ca = save_dict["MM_GatedFusion_cal"].mean(axis=0)
    p_mm_te = save_dict["MM_GatedFusion_test"].mean(axis=0)

    Z_ca = np.column_stack([_logit(p_tab_ca), _logit(p_res_ca), _logit(p_inc_ca), _logit(p_mm_ca)])
    Z_te = np.column_stack([_logit(p_tab_te), _logit(p_res_te), _logit(p_inc_te), _logit(p_mm_te)])
    meta_lr = LogisticRegression(C=0.5, max_iter=500)
    meta_lr.fit(Z_ca, y_ca)
    p_fusion_ca = np.clip(meta_lr.predict_proba(Z_ca)[:, 1], eps, 1.0 - eps)
    p_fusion_te = np.clip(meta_lr.predict_proba(Z_te)[:, 1], eps, 1.0 - eps)
    save_dict["MM_MetaFusion_cal"] = p_fusion_ca.astype(np.float32)
    save_dict["MM_MetaFusion_test"] = p_fusion_te.astype(np.float32)

    meta_metrics = evaluate_probabilistic_predictions(y_te, p_fusion_te)
    print(
        f"  [SUMMARY MM-MetaFusion   ] AUROC={meta_metrics['auroc']:.4f} | PR-AUC={meta_metrics['pr_auc']:.4f} "
        f"| Brier={meta_metrics['brier']:.4f} | ECE={meta_metrics['ece']:.4f} | weights={meta_lr.coef_[0].round(3).tolist()}",
        flush=True,
    )

    np.savez_compressed(out_dir / "ptbxl_multimodal_oot.npz", **save_dict)

    # 4. Run ALL 14 Conformal / Delay-Aware Risk Controllers on BOTH Clinical-TabOnly AND MM-MetaFusion!
    print("[ptbxl-mm] Evaluating all 14 conformal controllers across modalities and delays...", flush=True)
    alpha = 0.10
    conformal_by_modality: Dict[str, object] = {}
    for mod_name, (p_c, p_t) in [
        ("Clinical-TabOnly", (p_tab_ca, p_tab_te)),
        ("ECG-WaveOnly (ResNet+Inception)", (0.5 * (p_res_ca + p_inc_ca), 0.5 * (p_res_te + p_inc_te))),
        ("MM-GatedFusion", (p_mm_ca, p_mm_te)),
        ("MM-MetaFusion", (p_fusion_ca, p_fusion_te)),
    ]:
        # Default operational delay tau=5
        ctrls = build_default_controllers(alpha=alpha, delay=5)
        mod_res = {}
        for cname, ctrl in ctrls.items():
            traj = ctrl.run(1.0 - p_c, y_ca, 1.0 - p_t, y_te)
            mod_res[cname] = evaluate_controller_trajectory(traj, alpha=alpha, fn_cost=10.0, fp_cost=1.0)
        conformal_by_modality[mod_name] = mod_res

    # Delay sweep & stochastic delay on MM-MetaFusion
    rng = np.random.default_rng(2026)
    delay_sweep: Dict[str, object] = {}
    for d in [0, 1, 5, 10, 20]:
        ctrls_d = build_default_controllers(alpha=alpha, delay=d)
        delay_sweep[f"tau_{d}"] = {
            cname: evaluate_controller_trajectory(
                ctrl.run(1.0 - p_fusion_ca, y_ca, 1.0 - p_fusion_te, y_te),
                alpha=alpha,
            )
            for cname, ctrl in ctrls_d.items()
        }
    stoch_sched = rng.integers(0, 11, size=len(y_te))
    ctrls_st = build_default_controllers(alpha=alpha, delay=10)
    delay_sweep["stochastic_0_10"] = {
        cname: evaluate_controller_trajectory(
            ctrl.run(1.0 - p_fusion_ca, y_ca, 1.0 - p_fusion_te, y_te, delay_schedule=stoch_sched),
            alpha=alpha,
        )
        for cname, ctrl in ctrls_st.items()
    }

    summary = {
        "device": dev_name,
        "dataset": "ptbxl_ecg_multimodal_12lead_100hz",
        "n_total": int(len(bundle.y)),
        "n_train": int(len(y_tr)),
        "n_cal": int(len(y_ca)),
        "n_test": int(len(y_te)),
        "n_pos_test": int(y_te.sum()),
        "prevalence": {"train": float(y_tr.mean()), "cal": float(y_ca.mean()), "test": float(y_te.mean())},
        "tabular_zoo": tab_metrics,
        "deep_and_multimodal": arch_summary,
        "mm_meta_fusion": {
            "metrics": meta_metrics,
            "meta_weights": {
                "Clinical_GBDT": float(meta_lr.coef_[0][0]),
                "ECG_ResNet1D_SE": float(meta_lr.coef_[0][1]),
                "ECG_Inception1D": float(meta_lr.coef_[0][2]),
                "MM_GatedFusion": float(meta_lr.coef_[0][3]),
            },
        },
        "conformal_by_modality_tau5": conformal_by_modality,
        "mm_delay_sweep": delay_sweep,
        "elapsed_sec": float(time.time() - t0),
    }
    (out_dir / "phase3b_ptbxl_multimodal_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== Phase 3B Multimodal PTB-XL DONE in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
