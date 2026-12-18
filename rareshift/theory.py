"""Exact numerical verifiers for Theorems 1, 2, and 3 in RareShift-CRC.

Theorem 1 (Rare-Event Collapse of Marginal Online Conformal Control):
    Whenever mean prevalence pi_bar <= alpha + eps_T, marginal validity permits FNR_T = 1.0.

Theorem 2 (Finite-Sample Pathwise Minority FNR Bound under Arbitrary Shift & Delay tau_max):
    For DARC-PID with constant integral gain gamma0 > 0 and bounded shift budget B_tot = b_drift + b_inflight + b_hedge,
    on ANY arbitrary sequence with N_T^+ > 0 positives and bounded label delay 0 <= tau_t <= tau_max:
        |FNR_T - alpha| <= (1 + B_tot) / (gamma0 * N_T^+) + (2 * tau_max + 1) / N_T^+.

Theorem 3 (Leakage-Inflation Lower Bound for Pre-Split Oversampling under Temporal Autocorrelation):
    Demonstrates quantitatively that pre-split SMOTE on autocorrelated rare-event streams inflates
    apparent PR-AUC toward 1 even under zero genuine out-of-time predictive signal.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold

from .controllers import DARCPIDController, MarginalACIController
from .metrics import evaluate_conformal_stream


def verify_theorem1_marginal_collapse(
    prevalences: Sequence[float] = (0.005, 0.01, 0.02, 0.05, 0.08, 0.15),
    alpha: float = 0.10,
    T: int = 4000,
    seed: int = 42,
) -> List[Dict[str, float]]:
    """Numerically verify Theorem 1: Marginal-ACI achieves ~alpha marginal error while collapsing FNR -> 1 when pi < alpha."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    for pi in prevalences:
        # Calibrated-but-noisy probabilities under mild shift
        cal_y = (rng.random(1000) < pi).astype(np.int32)
        if np.sum(cal_y) < 3:
            cal_y[:3] = 1
        cal_p = np.clip(np.where(cal_y == 1, rng.beta(2.2, 4.5, 1000), rng.beta(0.6, 12.0, 1000)), 1e-4, 1 - 1e-4)

        test_y = (rng.random(T) < pi).astype(np.int32)
        if np.sum(test_y) < 5:
            test_y[:5] = 1
        test_p = np.clip(np.where(test_y == 1, rng.beta(1.8, 5.5, T), rng.beta(0.6, 12.0, T)), 1e-4, 1 - 1e-4)

        marg = MarginalACIController(gamma=0.02).run_stream(cal_p, cal_y, test_p, test_y, alpha=alpha, delay=0)
        darc = DARCPIDController().run_stream(cal_p, cal_y, test_p, test_y, alpha=alpha, delay=0)

        m_marg = evaluate_conformal_stream(test_y, marg)
        m_darc = evaluate_conformal_stream(test_y, darc)
        rows.append(
            {
                "prevalence": float(pi),
                "alpha": float(alpha),
                "thm1_worst_case_lower_bound": float(min(1.0, alpha / max(pi, 1e-9))),
                "marginal_aci_marginal_err": float(m_marg["marginal_err"]),
                "marginal_aci_fnr": float(m_marg["fnr"]),
                "darc_pid_fnr": float(m_darc["fnr"]),
            }
        )
    return rows


def verify_theorem2_delayed_fnr_bound(
    delays: Sequence[int] = (0, 1, 5, 15, 30, 50),
    alpha: float = 0.10,
    gamma0: float = 0.05,
    T: int = 6000,
    prevalence: float = 0.05,
    seed: int = 123,
) -> List[Dict[str, float]]:
    """Numerically verify Theorem 2 deterministic pathwise bound under severe adversarial drift + delay."""
    rng = np.random.default_rng(seed)
    cal_y = (rng.random(1200) < prevalence).astype(np.int32)
    cal_p = np.clip(np.where(cal_y == 1, rng.beta(3.0, 2.0, 1200), rng.beta(0.8, 10.0, 1200)), 1e-4, 1 - 1e-4)

    # Adversarial multi-regime shift: sudden probability collapse at T/3 and oscillating drift at 2T/3
    test_y = (rng.random(T) < prevalence).astype(np.int32)
    t_idx = np.arange(T)
    base_pos_p = rng.beta(3.0, 2.0, T)
    base_neg_p = rng.beta(0.8, 10.0, T)
    # Apply harsh regime shift (drops positive scores by 0.45 in regime 2, sinusoidal in regime 3)
    shift = np.where(t_idx < T // 3, 0.0, np.where(t_idx < 2 * T // 3, -0.45, -0.25 + 0.25 * np.sin(t_idx / 80.0)))
    test_p = np.clip(np.where(test_y == 1, base_pos_p + shift, base_neg_p + 0.1 * shift), 1e-4, 1 - 1e-4)

    n_pos = int(np.sum(test_y == 1))
    rows: List[Dict[str, float]] = []
    for tau in delays:
        ctrl = DARCPIDController(gamma0=gamma0, b_drift=0.08, b_inflight=0.05, b_hedge=0.08)
        res = ctrl.run_stream(cal_p, cal_y, test_p, test_y, alpha=alpha, delay=tau)
        b_tot = float(res.meta["b_total"])
        m = evaluate_conformal_stream(test_y, res)
        empirical_abs_gap = abs(m["fnr"] - alpha)
        theoretical_bound = (1.0 + b_tot) / (gamma0 * n_pos) + (2.0 * tau + 1.0) / n_pos
        rows.append(
            {
                "delay": int(tau),
                "n_pos": n_pos,
                "alpha": float(alpha),
                "empirical_fnr": float(m["fnr"]),
                "empirical_abs_gap": float(empirical_abs_gap),
                "theoretical_bound": float(theoretical_bound),
                "bound_satisfied": bool(empirical_abs_gap <= theoretical_bound + 1e-12),
                "min_alpha1_state": float(np.min(res.alpha1_trace)),
                "max_alpha1_state": float(np.max(res.alpha1_trace)),
                "theoretical_state_lo": float(-b_tot - gamma0 * (1.0 - alpha) * (tau + 1)),
                "theoretical_state_hi": float(1.0 + b_tot + gamma0 * alpha * (tau + 1)),
            }
        )
    return rows


def verify_theorem3_smote_leakage_inflation(
    rhos: Sequence[float] = (0.0, 0.6, 0.85, 0.95),
    n_steps: int = 1200,
    n_features: int = 8,
    prevalence: float = 0.05,
    seed: int = 7,
) -> List[Dict[str, float]]:
    """Verify Theorem 3: Pre-split SMOTE + random CV on an autocorrelated NULL-SIGNAL process
    creates massive illusory PR-AUC inflation whereas chronological walk-forward stays at baseline prevalence."""
    rng = np.random.default_rng(seed)
    rows: List[Dict[str, float]] = []
    for rho in rhos:
        # Generate AR(1) feature trajectory X_t completely INDEPENDENT of random clustered rare events Y_t
        X = np.zeros((n_steps, n_features), dtype=np.float64)
        eps = rng.normal(0.0, 1.0, size=(n_steps, n_features))
        scale = np.sqrt(max(1.0 - rho * rho, 1e-4))
        for t in range(1, n_steps):
            X[t] = rho * X[t - 1] + scale * eps[t]

        # Rare positive bursts independent of X (true out-of-time Bayes AUROC = 0.50, PR-AUC = prevalence)
        y = np.zeros(n_steps, dtype=np.int32)
        p_stay = min(0.85, max(0.05, rho * 0.75))
        p_enter = prevalence * (1.0 - p_stay) / max(1.0 - prevalence, 1e-3)
        for t in range(1, n_steps):
            y[t] = int(rng.random() < (p_stay if y[t - 1] == 1 else p_enter))
        if np.sum(y) < 12:
            y[100:112] = 1

        # 1. Clean chronological holdout (last 30%)
        split = int(0.7 * n_steps)
        clf_clean = RandomForestClassifier(n_estimators=60, max_depth=8, random_state=seed)
        clf_clean.fit(X[:split], y[:split])
        p_clean = clf_clean.predict_proba(X[split:])[:, 1]
        clean_prauc = float(average_precision_score(y[split:], p_clean)) if np.sum(y[split:]) > 0 else float("nan")
        clean_auroc = float(roc_auc_score(y[split:], p_clean)) if np.sum(y[split:]) > 0 else float("nan")

        # 2. Leaky pre-split interpolation oversampling (SMOTE-like 1-NN interpolation) + random 5-fold CV
        pos_idx = np.where(y == 1)[0]
        X_pos = X[pos_idx]
        n_syn = int(np.sum(y == 0)) - len(pos_idx)
        # Generate synthetic minority samples via nearest-neighbor linear interpolation BEFORE split
        dists = np.linalg.norm(X_pos[:, None, :] - X_pos[None, :, :], axis=2)
        np.fill_diagonal(dists, np.inf)
        nn_idx = np.argmin(dists, axis=1)
        chosen = rng.integers(0, len(pos_idx), size=max(n_syn, 1))
        lam = rng.random((len(chosen), 1))
        X_syn = X_pos[chosen] + lam * (X_pos[nn_idx[chosen]] - X_pos[chosen])
        X_leak = np.vstack([X, X_syn])
        y_leak = np.concatenate([y, np.ones(len(X_syn), dtype=np.int32)])

        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
        oof = np.zeros(len(y_leak), dtype=np.float64)
        for tr, va in skf.split(X_leak, y_leak):
            clf_l = RandomForestClassifier(n_estimators=60, max_depth=12, random_state=seed)
            clf_l.fit(X_leak[tr], y_leak[tr])
            oof[va] = clf_l.predict_proba(X_leak[va])[:, 1]

        leaky_prauc = float(average_precision_score(y_leak, oof))
        leaky_auroc = float(roc_auc_score(y_leak, oof))
        rows.append(
            {
                "rho": float(rho),
                "true_prevalence": float(np.mean(y)),
                "clean_temporal_auroc": clean_auroc,
                "clean_temporal_prauc": clean_prauc,
                "leaky_presplit_smote_auroc": leaky_auroc,
                "leaky_presplit_smote_prauc": leaky_prauc,
                "prauc_inflation": float(leaky_prauc - clean_prauc) if not np.isnan(clean_prauc) else float("nan"),
            }
        )
    return rows
