"""Evaluation metrics, asymmetric operational risk cost, and Friedman/Nemenyi significance tests."""

from __future__ import annotations

from typing import Dict, List, Sequence

import numpy as np
from scipy import stats
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from .controllers import ConformalResult


def expected_calibration_error(y_true: np.ndarray, probs: np.ndarray, n_bins: int = 15) -> float:
    """Compute L1 Expected Calibration Error (ECE) with uniform probability bins."""
    y_true = np.asarray(y_true, dtype=np.float64)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 0.0, 1.0)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        lo, hi = edges[i], edges[i + 1]
        mask = (probs >= lo) & (probs <= hi if i == n_bins - 1 else probs < hi)
        if np.any(mask):
            ece += (np.sum(mask) / n) * abs(float(np.mean(y_true[mask])) - float(np.mean(probs[mask])))
    return float(ece)


def evaluate_probabilistic_predictions(y_true: np.ndarray, probs: np.ndarray) -> Dict[str, float]:
    """Compute rare-event discrimination and probability calibration metrics."""
    y_true = np.asarray(y_true, dtype=np.int32)
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0 - 1e-7)
    n_pos = int(np.sum(y_true == 1))
    if n_pos == 0 or n_pos == len(y_true):
        return {
            "n": int(len(y_true)),
            "n_pos": n_pos,
            "prevalence": float(n_pos / max(len(y_true), 1)),
            "auroc": float("nan"),
            "pr_auc": float("nan"),
            "brier": float(brier_score_loss(y_true, probs)),
            "ece": expected_calibration_error(y_true, probs),
        }
    return {
        "n": int(len(y_true)),
        "n_pos": n_pos,
        "prevalence": float(n_pos / len(y_true)),
        "auroc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "brier": float(brier_score_loss(y_true, probs)),
        "ece": expected_calibration_error(y_true, probs),
    }


def asymmetric_expected_cost(
    y_true: np.ndarray,
    zones: np.ndarray,
    in_set_1: np.ndarray,
    c_fn: float = 20.0,
    c_fp: float = 1.0,
    c_mon: float = 0.25,
) -> float:
    """Average per-step operational risk cost under three-zone decision policy.

    - Missed hazard (y=1, 1 not in C_t): cost c_fn
    - False Evacuate-Alert (y=0, zone==2): cost c_fp
    - Uncertain-Monitor on safe step (y=0, zone==1): cost c_mon (heightened monitoring, cheaper than full false evacuation)
    - True Alert or True Monitor on hazard (y=1, 1 in C_t): 0 missed-hazard cost (plus small c_mon if monitor-only)
    """
    y_true = np.asarray(y_true, dtype=np.int32)
    zones = np.asarray(zones, dtype=np.int32)
    in_set_1 = np.asarray(in_set_1, dtype=bool)

    missed = (y_true == 1) & (~in_set_1)
    false_alert = (y_true == 0) & (zones == 2)
    false_mon = (y_true == 0) & (zones == 1)
    true_mon = (y_true == 1) & (zones == 1)

    total_cost = (
        c_fn * float(np.sum(missed))
        + c_fp * float(np.sum(false_alert))
        + c_mon * float(np.sum(false_mon))
        + 0.1 * c_mon * float(np.sum(true_mon))
    )
    return float(total_cost / max(len(y_true), 1))


def evaluate_conformal_stream(
    y_true: np.ndarray,
    res: ConformalResult,
    burst_window_pos: int = 20,
    cost_ratios: Sequence[float] = (5.0, 20.0, 50.0, 100.0),
) -> Dict[str, float]:
    """Comprehensive evaluation of a streaming conformal risk controller."""
    y_true = np.asarray(y_true, dtype=np.int32)
    T = len(y_true)
    pos_mask = y_true == 1
    neg_mask = y_true == 0
    n_pos = int(np.sum(pos_mask))
    n_neg = int(np.sum(neg_mask))

    # Minority False Negative Rate (missed hazard rate)
    fnr = float(np.mean(~res.in_set_1[pos_mask])) if n_pos > 0 else float("nan")
    fnr_gap = float(fnr - res.alpha_target) if n_pos > 0 else float("nan")
    fnr_excess = float(max(0.0, fnr_gap)) if n_pos > 0 else float("nan")

    # Marginal miscoverage
    covered = np.where(pos_mask, res.in_set_1, res.in_set_0)
    marginal_err = float(1.0 - np.mean(covered))

    # Operational efficiency metrics
    alarm_or_mon_rate = float(np.mean(res.in_set_1))
    safe_cleared_rate = float(np.mean(res.zone == 0))
    monitor_rate = float(np.mean(res.zone == 1))
    evacuate_rate = float(np.mean(res.zone == 2))
    fpr_total = float(np.mean(res.in_set_1[neg_mask])) if n_neg > 0 else float("nan")
    avg_set_size = float(np.mean(res.in_set_0.astype(np.float64) + res.in_set_1.astype(np.float64)))

    # Worst-case rolling minority FNR over sliding windows of `burst_window_pos` positive events
    pos_errs = (~res.in_set_1[pos_mask]).astype(np.float64)
    if n_pos >= burst_window_pos and burst_window_pos > 0:
        csum = np.cumsum(np.insert(pos_errs, 0, 0.0))
        rolling_fnr = (csum[burst_window_pos:] - csum[:-burst_window_pos]) / float(burst_window_pos)
        worst_burst_fnr = float(np.max(rolling_fnr))
    elif n_pos > 0:
        worst_burst_fnr = fnr
    else:
        worst_burst_fnr = float("nan")

    out: Dict[str, float] = {
        "n_steps": int(T),
        "n_pos": n_pos,
        "prevalence": float(n_pos / max(T, 1)),
        "alpha_target": float(res.alpha_target),
        "delay": int(res.delay),
        "fnr": fnr,
        "fnr_gap": fnr_gap,
        "fnr_excess": fnr_excess,
        "worst_burst_fnr": worst_burst_fnr,
        "marginal_err": marginal_err,
        "alarm_rate": alarm_or_mon_rate,
        "safe_cleared_rate": safe_cleared_rate,
        "monitor_rate": monitor_rate,
        "evacuate_rate": evacuate_rate,
        "fpr_total": fpr_total,
        "avg_set_size": avg_set_size,
    }
    for r in cost_ratios:
        out[f"cost_r{int(r)}"] = asymmetric_expected_cost(
            y_true=y_true,
            zones=res.zone,
            in_set_1=res.in_set_1,
            c_fn=float(r),
            c_fp=1.0,
            c_mon=0.25,
        )
    return out


def friedman_nemenyi_summary(
    score_matrix: np.ndarray,
    method_names: Sequence[str],
    lower_is_better: bool = True,
    alpha: float = 0.05,
) -> Dict[str, object]:
    """Compute Friedman omnibus test and average ranks + Nemenyi critical difference (CD).

    Parameters
    ----------
    score_matrix : np.ndarray of shape (n_benchmarks, n_methods)
    """
    M = np.asarray(score_matrix, dtype=np.float64)
    n_bench, k = M.shape
    if n_bench < 2 or k < 2:
        raise ValueError("Need at least 2 benchmarks and 2 methods for Friedman test.")

    ranks = np.zeros_like(M)
    for i in range(n_bench):
        row = M[i] if lower_is_better else -M[i]
        ranks[i] = stats.rankdata(row, method="average")

    avg_ranks = np.mean(ranks, axis=0)
    stat, p_val = stats.friedmanchisquare(*[M[:, j] for j in range(k)])

    # Studentized range q_alpha / sqrt(2) for Nemenyi two-sided alpha=0.05 (exact via scipy studentized_range)
    q_alpha = float(stats.studentized_range.ppf(1.0 - alpha, k, np.inf) / np.sqrt(2.0))
    cd = float(q_alpha * np.sqrt(k * (k + 1.0) / (6.0 * n_bench)))

    return {
        "n_benchmarks": int(n_bench),
        "n_methods": int(k),
        "friedman_chi2": float(stat),
        "friedman_p": float(p_val),
        "nemenyi_cd_005": cd,
        "avg_ranks": {str(name): float(r) for name, r in zip(method_names, avg_ranks)},
    }
