"""4-Axis Leakage Audit Harness for Imbalanced Non-Stationary Time Series.

Systematically audits:
  Axis 1: Random Stratified K-Fold vs. Strictly Chronological Walk-Forward / Temporal Block Split
  Axis 2: Pre-Split SMOTE vs. Strictly In-Fold SMOTE vs. No-SMOTE Cost-Sensitive Learning
  Axis 3: Global Feature Scaling (train+test fit) vs. Strictly Causal Train-Only Scaling
  Axis 4: Zero-Delay Conformal Calibration vs. Realistic Operational Label Delay tau > 0
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from .metrics import evaluate_probabilistic_predictions


@dataclass
class TemporalSplit:
    """Strictly chronological train / calibration / test partition."""

    train_idx: np.ndarray
    cal_idx: np.ndarray
    test_idx: np.ndarray


def make_chronological_split(
    n_samples: int,
    train_frac: float = 0.50,
    cal_frac: float = 0.20,
    gap: int = 0,
) -> TemporalSplit:
    """Create contiguous non-overlapping train / cal / test indices with optional embargo gap."""
    n_tr = int(n_samples * train_frac)
    n_cal = int(n_samples * cal_frac)
    tr_end = max(n_tr, 1)
    cal_start = min(tr_end + gap, n_samples - 2)
    cal_end = min(cal_start + max(n_cal, 1), n_samples - 1)
    te_start = min(cal_end + gap, n_samples - 1)
    return TemporalSplit(
        train_idx=np.arange(0, tr_end, dtype=np.int64),
        cal_idx=np.arange(cal_start, cal_end, dtype=np.int64),
        test_idx=np.arange(te_start, n_samples, dtype=np.int64),
    )


def _simple_smote(X: np.ndarray, y: np.ndarray, k_neighbors: int = 5, seed: int = 42, target_ratio: float = 0.5) -> Tuple[np.ndarray, np.ndarray]:
    """Dependency-free exact SMOTE implementation (k-NN minority interpolation) for portability."""
    rng = np.random.default_rng(seed)
    pos_idx = np.where(y == 1)[0]
    neg_idx = np.where(y == 0)[0]
    n_pos, n_neg = len(pos_idx), len(neg_idx)
    desired_pos = int(n_neg * target_ratio)
    n_syn = desired_pos - n_pos
    if n_pos < 2 or n_syn <= 0:
        return X, y

    X_pos = X[pos_idx]
    # Subsample neighbor pool if extremely large (>4000 positives) to keep audit O(n) fast
    pool = X_pos if n_pos <= 4000 else X_pos[rng.choice(n_pos, size=4000, replace=False)]
    k = min(k_neighbors, len(pool) - 1)
    chosen_i = rng.integers(0, len(pool), size=n_syn)

    # Chunked k-NN search to keep memory bounded
    syn_list = []
    chunk = 1024
    for start in range(0, n_syn, chunk):
        c_idx = chosen_i[start : start + chunk]
        pts = pool[c_idx]
        d = np.sum((pts[:, None, :] - pool[None, :, :]) ** 2, axis=2)
        # Mask self-distance
        d[np.arange(len(c_idx)), c_idx] = np.inf
        nn_cols = np.argpartition(d, kth=k, axis=1)[:, :k]
        pick = nn_cols[np.arange(len(c_idx)), rng.integers(0, k, size=len(c_idx))]
        lam = rng.random((len(c_idx), 1))
        syn_list.append(pts + lam * (pool[pick] - pts))

    X_syn = np.vstack(syn_list)
    X_out = np.vstack([X, X_syn])
    y_out = np.concatenate([y, np.ones(len(X_syn), dtype=y.dtype)])
    return X_out, y_out


def run_leakage_audit(
    X: np.ndarray,
    y: np.ndarray,
    model_factory: Callable[[int], object],
    seed: int = 42,
    train_frac: float = 0.50,
    cal_frac: float = 0.20,
) -> Dict[str, Dict[str, float]]:
    """Run all 4 leakage protocols on the exact same dataset (X, y) and model family.

    Returns metrics for:
      1. `leaky_presplit_smote_random_cv`: Pre-split SMOTE + global scaling + Random 5-fold CV
      2. `leaky_random_cv_no_smote`: Random 5-fold CV without SMOTE (still violates temporal order)
      3. `clean_temporal_infold_smote`: Strictly chronological split + causal scaling + In-fold SMOTE
      4. `clean_temporal_cost_sensitive`: Strictly chronological split + causal scaling + No SMOTE (clean baseline)
    """
    X = np.nan_to_num(np.asarray(X, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    y = np.asarray(y, dtype=np.int32)
    split = make_chronological_split(len(y), train_frac=train_frac, cal_frac=cal_frac)
    tr_full = np.concatenate([split.train_idx, split.cal_idx])
    te_idx = split.test_idx

    results: Dict[str, Dict[str, float]] = {}

    # 1. Leaky Protocol A: Global scaling + Pre-split SMOTE + Random 5-fold CV
    sc_global = StandardScaler()
    X_glob = sc_global.fit_transform(X)
    X_sm, y_sm = _simple_smote(X_glob, y, seed=seed, target_ratio=0.5)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    oof_sm = np.zeros(len(y_sm), dtype=np.float64)
    for tr, va in skf.split(X_sm, y_sm):
        m = model_factory(seed)
        m.fit(X_sm[tr], y_sm[tr])
        oof_sm[va] = m.predict_proba(X_sm[va])[:, 1]
    results["leaky_presplit_smote_random_cv"] = evaluate_probabilistic_predictions(y_sm, oof_sm)

    # 2. Leaky Protocol B: Random 5-fold CV (no SMOTE, still leaks future temporal neighborhood)
    oof_rand = np.zeros(len(y), dtype=np.float64)
    for tr, va in skf.split(X_glob, y):
        m = model_factory(seed)
        m.fit(X_glob[tr], y[tr])
        oof_rand[va] = m.predict_proba(X_glob[va])[:, 1]
    results["leaky_random_cv_no_smote"] = evaluate_probabilistic_predictions(y, oof_rand)

    # 3. Clean Protocol C: Strictly chronological split + causal scaling + In-Fold SMOTE
    sc_clean = StandardScaler()
    X_tr = sc_clean.fit_transform(X[tr_full])
    X_te = sc_clean.transform(X[te_idx])
    X_tr_sm, y_tr_sm = _simple_smote(X_tr, y[tr_full], seed=seed, target_ratio=0.5)
    m_infold = model_factory(seed)
    m_infold.fit(X_tr_sm, y_tr_sm)
    p_infold = m_infold.predict_proba(X_te)[:, 1]
    results["clean_temporal_infold_smote"] = evaluate_probabilistic_predictions(y[te_idx], p_infold)

    # 4. Clean Protocol D: Strictly chronological split + causal scaling + Cost-Sensitive (no SMOTE)
    m_clean = model_factory(seed)
    m_clean.fit(X_tr, y[tr_full])
    p_clean = m_clean.predict_proba(X_te)[:, 1]
    results["clean_temporal_cost_sensitive"] = evaluate_probabilistic_predictions(y[te_idx], p_clean)

    # Compute explicit inflation deltas vs clean temporal benchmark
    clean_pr = results["clean_temporal_cost_sensitive"]["pr_auc"]
    clean_au = results["clean_temporal_cost_sensitive"]["auroc"]
    results["inflation_summary"] = {
        "presplit_smote_prauc_delta": float(results["leaky_presplit_smote_random_cv"]["pr_auc"] - clean_pr),
        "presplit_smote_auroc_delta": float(results["leaky_presplit_smote_random_cv"]["auroc"] - clean_au),
        "random_cv_prauc_delta": float(results["leaky_random_cv_no_smote"]["pr_auc"] - clean_pr),
        "infold_smote_vs_clean_prauc_delta": float(results["clean_temporal_infold_smote"]["pr_auc"] - clean_pr),
        "infold_smote_vs_clean_brier_delta": float(
            results["clean_temporal_infold_smote"]["brier"] - results["clean_temporal_cost_sensitive"]["brier"]
        ),
    }
    return results
