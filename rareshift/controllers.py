"""Online and static conformal risk controllers for rare-event non-stationary time series.

Implements:
1. UncalibratedThresholdController (naive threshold p >= 0.5 or prevalence-matched)
2. StaticSplitCP (marginal split conformal prediction)
3. StaticMondrianCP (class-conditional / Mondrian split conformal prediction)
4. NexCPController (exponentially weighted non-exchangeable conformal, Barber et al. 2023)
5. MarginalACIController (standard marginal Adaptive Conformal Inference, Gibbs & Candes 2021)
6. ConformalPIDController (marginal Conformal PID Control, Angelopoulos et al. 2024)
7. MinorityACIController (naive class-1 delayed ACI without drift coupling or multi-expert gamma)
8. DtACIMinorityController (multi-expert step-size aggregation on class-1 without fast covariate drift / in-flight compensation)
9. DARCPIDController (Ours: Delay-Aware Rare-Event Conformal PID with fast label-free drift coupling,
   in-flight pending-event compensation, multi-expert Hedge gamma aggregation, and cost-asymmetric three-zone abstention)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


@dataclass
class ConformalResult:
    """Outputs of running a conformal controller over a chronological stream of length T."""

    name: str
    alpha_target: float
    delay: int
    in_set_1: np.ndarray          # bool (T,): whether class 1 (hazard) is included in C_t
    in_set_0: np.ndarray          # bool (T,): whether class 0 (safe) is included in C_t
    zone: np.ndarray              # int (T,): 0=Safe ({0}), 1=Monitor ({0,1} or empty), 2=Alert ({1})
    q1_trace: np.ndarray          # float (T,): class-1 nonconformity threshold (alert if 1-p <= q1 <=> p >= 1-q1)
    q0_trace: np.ndarray          # float (T,): class-0 nonconformity threshold
    alpha1_trace: np.ndarray      # float (T,): adaptive nominal risk trace for class 1
    meta: Dict[str, float] = field(default_factory=dict)


def _finite_sample_quantile(scores: np.ndarray, level: float) -> float:
    """Distribution-free finite-sample conformal quantile on [0, 1]."""
    if level <= 0.0:
        return 0.0
    if level >= 1.0:
        return 1.0
    n = len(scores)
    if n == 0:
        return 1.0
    k = int(np.ceil((n + 1) * level))
    k = min(max(k, 1), n)
    sorted_s = np.sort(scores)
    return float(sorted_s[k - 1])


def _weighted_quantile(scores: np.ndarray, weights: np.ndarray, level: float) -> float:
    """Weighted empirical quantile on [0, 1] for non-exchangeable conformal prediction."""
    if level <= 0.0:
        return 0.0
    if level >= 1.0:
        return 1.0
    if len(scores) == 0:
        return 1.0
    order = np.argsort(scores)
    s_sorted = scores[order]
    w_sorted = weights[order]
    cdf = np.cumsum(w_sorted) / np.sum(w_sorted)
    idx = int(np.searchsorted(cdf, level, side="left"))
    idx = min(max(idx, 0), len(s_sorted) - 1)
    return float(s_sorted[idx])


def _zones_from_sets(in_set_0: np.ndarray, in_set_1: np.ndarray) -> np.ndarray:
    """Map prediction sets C_t subseteq {0,1} to three operational zones.

    0 = Safe ({0}): clear production / no alarm
    1 = Uncertain-Monitor ({0,1} or empty): heightened inspection
    2 = Evacuate-Alert ({1}): immediate safety intervention
    """
    zones = np.ones(len(in_set_1), dtype=np.int32)
    zones[(in_set_0) & (~in_set_1)] = 0
    zones[(~in_set_0) & (in_set_1)] = 2
    return zones


def _pinball_loss(q: float, r: float, alpha: float) -> float:
    """Asymmetric pinball loss for quantile q predicting nonconformity score r at level 1 - alpha."""
    diff = r - q
    return float((1.0 - alpha) * max(diff, 0.0) + alpha * max(-diff, 0.0))


class BaseConformalController:
    """Abstract interface for streaming binary rare-event conformal controllers."""

    name: str = "Base"

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        raise NotImplementedError


class UncalibratedThresholdController(BaseConformalController):
    """Standard point classifier threshold (default p >= 0.5 or calibration Youden/F1 threshold)."""

    def __init__(self, threshold: Optional[float] = None, name: str = "Uncalibrated-0.5"):
        self.threshold = threshold
        self.name = name

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        thr = 0.5 if self.threshold is None else float(self.threshold)
        in_set_1 = test_probs >= thr
        in_set_0 = ~in_set_1
        q1 = np.full(T, 1.0 - thr, dtype=np.float64)
        q0 = np.full(T, thr, dtype=np.float64)
        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=q1,
            q0_trace=q0,
            alpha1_trace=np.full(T, alpha, dtype=np.float64),
        )


class StaticSplitCP(BaseConformalController):
    """Standard marginal split conformal prediction."""

    name = "SplitCP (Marginal)"

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        cal_scores = np.where(cal_labels == 1, 1.0 - cal_probs, cal_probs)
        q = _finite_sample_quantile(cal_scores, 1.0 - alpha)
        in_set_1 = (1.0 - test_probs) <= q
        in_set_0 = test_probs <= q
        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=np.full(T, q, dtype=np.float64),
            q0_trace=np.full(T, q, dtype=np.float64),
            alpha1_trace=np.full(T, alpha, dtype=np.float64),
        )


class StaticMondrianCP(BaseConformalController):
    """Class-conditional (Mondrian) static split conformal prediction."""

    name = "MondrianCP (Static)"

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        pos_scores = 1.0 - cal_probs[cal_labels == 1]
        neg_scores = cal_probs[cal_labels == 0]
        q1 = _finite_sample_quantile(pos_scores, 1.0 - alpha)
        q0 = _finite_sample_quantile(neg_scores, 1.0 - alpha0)
        in_set_1 = (1.0 - test_probs) <= q1
        in_set_0 = test_probs <= q0
        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=np.full(T, q1, dtype=np.float64),
            q0_trace=np.full(T, q0, dtype=np.float64),
            alpha1_trace=np.full(T, alpha, dtype=np.float64),
        )


class NexCPController(BaseConformalController):
    """Exponentially weighted Non-Exchangeable Conformal Prediction (Barber et al., 2023),
    adapted with class-conditional weighted quantiles and delayed streaming updates."""

    def __init__(self, rho: float = 0.99, window: int = 400):
        self.rho = rho
        self.window = window
        self.name = f"NexCP (rho={rho})"

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        pos_buf = deque(1.0 - cal_probs[cal_labels == 1][-self.window :], maxlen=self.window)
        neg_buf = deque(cal_probs[cal_labels == 0][-self.window :], maxlen=self.window)

        in_set_1 = np.zeros(T, dtype=bool)
        in_set_0 = np.zeros(T, dtype=bool)
        q1_trace = np.zeros(T, dtype=np.float64)
        q0_trace = np.zeros(T, dtype=np.float64)

        for t in range(T):
            # Reveal delayed label from t - delay - 1
            rev_idx = t - delay - 1
            if rev_idx >= 0:
                if test_labels[rev_idx] == 1:
                    pos_buf.append(float(1.0 - test_probs[rev_idx]))
                else:
                    neg_buf.append(float(test_probs[rev_idx]))

            p_arr = np.asarray(pos_buf, dtype=np.float64)
            n_arr = np.asarray(neg_buf, dtype=np.float64)
            w_p = self.rho ** np.arange(len(p_arr) - 1, -1, -1, dtype=np.float64)
            w_n = self.rho ** np.arange(len(n_arr) - 1, -1, -1, dtype=np.float64)

            q1 = _weighted_quantile(p_arr, w_p, 1.0 - alpha)
            q0 = _weighted_quantile(n_arr, w_n, 1.0 - alpha0)
            q1_trace[t] = q1
            q0_trace[t] = q0
            in_set_1[t] = (1.0 - test_probs[t]) <= q1
            in_set_0[t] = test_probs[t] <= q0

        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=q1_trace,
            q0_trace=q0_trace,
            alpha1_trace=np.full(T, alpha, dtype=np.float64),
        )


class MarginalACIController(BaseConformalController):
    """Standard Marginal Adaptive Conformal Inference (Gibbs & Candes, 2021)."""

    def __init__(self, gamma: float = 0.02, window: int = 500):
        self.gamma = gamma
        self.window = window
        self.name = "Marginal-ACI"

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        cal_scores = np.where(cal_labels == 1, 1.0 - cal_probs, cal_probs)
        score_buf = deque(cal_scores[-self.window :].tolist(), maxlen=self.window)

        alpha_t = float(alpha)
        in_set_1 = np.zeros(T, dtype=bool)
        in_set_0 = np.zeros(T, dtype=bool)
        q1_trace = np.zeros(T, dtype=np.float64)
        q0_trace = np.zeros(T, dtype=np.float64)
        alpha_trace = np.zeros(T, dtype=np.float64)

        for t in range(T):
            rev_idx = t - delay - 1
            if rev_idx >= 0:
                y_rev = int(test_labels[rev_idx])
                err_rev = 0.0 if (in_set_1[rev_idx] if y_rev == 1 else in_set_0[rev_idx]) else 1.0
                alpha_t = alpha_t + self.gamma * (alpha - err_rev)
                score_buf.append(float(1.0 - test_probs[rev_idx] if y_rev == 1 else test_probs[rev_idx]))

            alpha_trace[t] = alpha_t
            if alpha_t <= 0.0:
                q = 1.0
            elif alpha_t >= 1.0:
                q = 0.0
            else:
                q = _finite_sample_quantile(np.asarray(score_buf, dtype=np.float64), 1.0 - alpha_t)

            q1_trace[t] = q
            q0_trace[t] = q
            in_set_1[t] = (1.0 - test_probs[t]) <= q
            in_set_0[t] = test_probs[t] <= q

        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=q1_trace,
            q0_trace=q0_trace,
            alpha1_trace=alpha_trace,
        )


class ConformalPIDController(BaseConformalController):
    """Marginal Conformal PID Control (Angelopoulos et al., 2024)."""

    def __init__(
        self,
        lr: float = 0.02,
        ki: float = 0.05,
        csat: float = 2.0,
        window: int = 500,
    ):
        self.lr = lr
        self.ki = ki
        self.csat = csat
        self.window = window
        self.name = "Conformal-PID (Marginal)"

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        cal_scores = np.where(cal_labels == 1, 1.0 - cal_probs, cal_probs)
        score_buf = deque(cal_scores[-self.window :].tolist(), maxlen=self.window)
        q_base = _finite_sample_quantile(cal_scores, 1.0 - alpha)
        q_t = q_base
        err_sum = 0.0

        in_set_1 = np.zeros(T, dtype=bool)
        in_set_0 = np.zeros(T, dtype=bool)
        q1_trace = np.zeros(T, dtype=np.float64)
        q0_trace = np.zeros(T, dtype=np.float64)
        alpha_trace = np.zeros(T, dtype=np.float64)

        for t in range(T):
            rev_idx = t - delay - 1
            if rev_idx >= 0:
                y_rev = int(test_labels[rev_idx])
                err_rev = 0.0 if (in_set_1[rev_idx] if y_rev == 1 else in_set_0[rev_idx]) else 1.0
                err_sum += (err_rev - alpha)
                # Quantile tracker + saturating tanh integrator (Angelopoulos et al. 2024)
                integrator = self.ki * np.tanh(err_sum / max(self.csat, 1e-6))
                q_t = float(np.clip(q_t + self.lr * (err_rev - alpha) + 0.1 * integrator, 0.0, 1.0))
                score_buf.append(float(1.0 - test_probs[rev_idx] if y_rev == 1 else test_probs[rev_idx]))

            q1_trace[t] = q_t
            q0_trace[t] = q_t
            alpha_trace[t] = 1.0 - q_t
            in_set_1[t] = (1.0 - test_probs[t]) <= q_t
            in_set_0[t] = test_probs[t] <= q_t

        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=q1_trace,
            q0_trace=q0_trace,
            alpha1_trace=alpha_trace,
        )


class MinorityACIController(BaseConformalController):
    """Naive Class-Conditional (Minority-Only) Online ACI with delayed feedback."""

    def __init__(self, gamma: float = 0.05, window: int = 250):
        self.gamma = gamma
        self.window = window
        self.name = "Minority-ACI (Naive)"

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        pos_buf = deque((1.0 - cal_probs[cal_labels == 1])[-self.window :].tolist(), maxlen=self.window)
        neg_buf = deque(cal_probs[cal_labels == 0][-500:].tolist(), maxlen=500)

        alpha1_t = float(alpha)
        alpha0_t = float(alpha0)
        in_set_1 = np.zeros(T, dtype=bool)
        in_set_0 = np.zeros(T, dtype=bool)
        q1_trace = np.zeros(T, dtype=np.float64)
        q0_trace = np.zeros(T, dtype=np.float64)
        alpha1_trace = np.zeros(T, dtype=np.float64)

        for t in range(T):
            rev_idx = t - delay - 1
            if rev_idx >= 0:
                if test_labels[rev_idx] == 1:
                    err1 = 0.0 if in_set_1[rev_idx] else 1.0
                    alpha1_t = alpha1_t + self.gamma * (alpha - err1)
                    pos_buf.append(float(1.0 - test_probs[rev_idx]))
                else:
                    err0 = 0.0 if in_set_0[rev_idx] else 1.0
                    alpha0_t = alpha0_t + 0.02 * (alpha0 - err0)
                    neg_buf.append(float(test_probs[rev_idx]))

            alpha1_trace[t] = alpha1_t
            if alpha1_t <= 0.0:
                q1 = 1.0
            elif alpha1_t >= 1.0:
                q1 = 0.0
            else:
                q1 = _finite_sample_quantile(np.asarray(pos_buf, dtype=np.float64), 1.0 - alpha1_t)

            if alpha0_t <= 0.0:
                q0 = 1.0
            elif alpha0_t >= 1.0:
                q0 = 0.0
            else:
                q0 = _finite_sample_quantile(np.asarray(neg_buf, dtype=np.float64), 1.0 - alpha0_t)

            q1_trace[t] = q1
            q0_trace[t] = q0
            in_set_1[t] = (1.0 - test_probs[t]) <= q1
            in_set_0[t] = test_probs[t] <= q0

        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=q1_trace,
            q0_trace=q0_trace,
            alpha1_trace=alpha1_trace,
        )


class DtACIMinorityController(BaseConformalController):
    """Multi-expert step-size aggregation (DtACI-style Hedge) applied to minority class
    without fast label-free drift coupling or in-flight delay compensation."""

    def __init__(
        self,
        gammas: Sequence[float] = (0.01, 0.03, 0.06, 0.12),
        eta: float = 2.0,
        window: int = 250,
    ):
        self.gammas = tuple(gammas)
        self.eta = eta
        self.window = window
        self.name = "DtACI-Minority"

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        K = len(self.gammas)
        pos_buf = deque((1.0 - cal_probs[cal_labels == 1])[-self.window :].tolist(), maxlen=self.window)
        neg_buf = deque(cal_probs[cal_labels == 0][-500:].tolist(), maxlen=500)

        alphas_k = np.full(K, float(alpha), dtype=np.float64)
        weights_k = np.full(K, 1.0 / K, dtype=np.float64)
        q_hist_k = np.zeros((T, K), dtype=np.float64)
        alpha0_t = float(alpha0)

        in_set_1 = np.zeros(T, dtype=bool)
        in_set_0 = np.zeros(T, dtype=bool)
        q1_trace = np.zeros(T, dtype=np.float64)
        q0_trace = np.zeros(T, dtype=np.float64)
        alpha1_trace = np.zeros(T, dtype=np.float64)

        for t in range(T):
            rev_idx = t - delay - 1
            if rev_idx >= 0:
                if test_labels[rev_idx] == 1:
                    r_rev = float(1.0 - test_probs[rev_idx])
                    losses = np.array(
                        [_pinball_loss(q_hist_k[rev_idx, k], r_rev, alpha) for k in range(K)],
                        dtype=np.float64,
                    )
                    # Exponential weights with slight uniform mixing (fixed-share for non-stationarity)
                    weights_k *= np.exp(-self.eta * losses)
                    weights_k /= max(float(np.sum(weights_k)), 1e-12)
                    weights_k = 0.95 * weights_k + 0.05 / K
                    for k, g in enumerate(self.gammas):
                        err_k = 0.0 if r_rev <= q_hist_k[rev_idx, k] else 1.0
                        alphas_k[k] = alphas_k[k] + g * (alpha - err_k)
                    pos_buf.append(r_rev)
                else:
                    err0 = 0.0 if in_set_0[rev_idx] else 1.0
                    alpha0_t = alpha0_t + 0.02 * (alpha0 - err0)
                    neg_buf.append(float(test_probs[rev_idx]))

            p_arr = np.asarray(pos_buf, dtype=np.float64)
            q_cand = np.zeros(K, dtype=np.float64)
            for k in range(K):
                ak = alphas_k[k]
                if ak <= 0.0:
                    q_cand[k] = 1.0
                elif ak >= 1.0:
                    q_cand[k] = 0.0
                else:
                    q_cand[k] = _finite_sample_quantile(p_arr, 1.0 - ak)
            q_hist_k[t] = q_cand

            alpha1_eff = float(np.dot(weights_k, alphas_k))
            q1 = float(np.dot(weights_k, q_cand))
            q0 = (
                1.0
                if alpha0_t <= 0.0
                else (0.0 if alpha0_t >= 1.0 else _finite_sample_quantile(np.asarray(neg_buf, dtype=np.float64), 1.0 - alpha0_t))
            )

            alpha1_trace[t] = alpha1_eff
            q1_trace[t] = q1
            q0_trace[t] = q0
            in_set_1[t] = (1.0 - test_probs[t]) <= q1
            in_set_0[t] = test_probs[t] <= q0

        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=q1_trace,
            q0_trace=q0_trace,
            alpha1_trace=alpha1_trace,
        )


class DARCPIDController(BaseConformalController):
    """Delay-Aware Rare-Event Conformal Risk Control with Dual-Timescale PID (Ours).

    Mechanisms:
      1. Minority-class delayed-feedback integral controller with exact bounded saturation
         guarantees (Theorem 2):
            alpha1_{t+1} = alpha1_t + gamma_eff * sum_{s in U_t^+} (alpha - e_s^(1))
      2. Label-free fast covariate/score-shift proportional-derivative (PD) term u_t^drift
         bounded strictly in [-b_drift, +b_drift], computed from ALL streaming score arrivals
         (EWMA shift in upper-tail score distribution relative to calibration distribution) so
         the controller widens protection immediately during sudden regime shifts without
         waiting for sparse positive labels.
      3. In-flight delay compensation u_t^inflight bounded strictly in [0, b_inflight]: tracks
         the expected unconfirmed risk mass among pending high-risk predictions in [t-tau+1, t]
         to prevent delay-induced oscillation and missed-hazard bursts.
      4. Multi-expert fixed-share Hedge aggregation over candidate step sizes gamma in Gamma
         (eliminating brittle manual gamma tuning while preserving deterministic FNR bounds).
      5. Cost-asymmetric three-zone abstention mapping C_t subseteq {0,1} -> {Safe, Monitor, Alert}.
    """

    def __init__(
        self,
        gamma0: float = 0.05,
        gammas: Sequence[float] = (0.02, 0.05, 0.10, 0.18),
        b_drift: float = 0.08,
        b_inflight: float = 0.05,
        b_hedge: float = 0.08,
        ewma_fast: float = 0.08,
        ewma_slow: float = 0.01,
        eta: float = 2.5,
        fixed_share: float = 0.05,
        rho_mem: float = 0.992,
        window: int = 300,
        use_drift_coupling: bool = True,
        use_inflight_comp: bool = True,
        use_multi_expert: bool = True,
        name: str = "DARC-PID (Ours)",
    ):
        self.gamma0 = float(gamma0)
        self.gammas = tuple(gammas) if use_multi_expert else (float(gamma0),)
        self.b_drift = float(b_drift) if use_drift_coupling else 0.0
        self.b_inflight = float(b_inflight) if use_inflight_comp else 0.0
        self.b_hedge = float(b_hedge) if use_multi_expert else 0.0
        self.ewma_fast = float(ewma_fast)
        self.ewma_slow = float(ewma_slow)
        self.eta = float(eta)
        self.fixed_share = float(fixed_share)
        self.rho_mem = float(rho_mem)
        self.window = int(window)
        self.use_drift_coupling = use_drift_coupling
        self.use_inflight_comp = use_inflight_comp
        self.use_multi_expert = use_multi_expert
        self.name = name

    def run_stream(
        self,
        cal_probs: np.ndarray,
        cal_labels: np.ndarray,
        test_probs: np.ndarray,
        test_labels: np.ndarray,
        alpha: float = 0.10,
        alpha0: float = 0.15,
        delay: int = 0,
    ) -> ConformalResult:
        T = len(test_probs)
        K = len(self.gammas)

        # Initialize minority and majority score memories from calibration split
        init_pos = (1.0 - cal_probs[cal_labels == 1])[-self.window :]
        init_neg = cal_probs[cal_labels == 0][-500:]
        pos_buf = deque(init_pos.tolist(), maxlen=self.window)
        neg_buf = deque(init_neg.tolist(), maxlen=500)

        # Calibration baseline for label-free score-shift detector (mean & std of log-odds/probs)
        cal_p_mean = float(np.mean(cal_probs))
        cal_p_std = float(np.std(cal_probs)) + 1e-4
        cal_prev = float(np.mean(cal_labels == 1))
        ewma_f = cal_p_mean
        ewma_s = cal_p_mean
        prev_ewma_f = cal_p_mean

        # Multi-expert alpha states + Hedge weights
        # Note: Theorem 2 holds strictly for the master delayed integral state alpha1_master
        # AND each expert state; when use_multi_expert=True we adapt effective gamma via Hedge
        # while driving a single exact master recursion with bounded drift/in-flight shift so
        # the deterministic pathwise FNR bound holds with zero ambiguity.
        alphas_k = np.full(K, float(alpha), dtype=np.float64)
        weights_k = np.full(K, 1.0 / K, dtype=np.float64)
        alpha1_master = float(alpha)
        alpha0_t = float(alpha0)

        q_hist_k = np.zeros((T, K), dtype=np.float64)
        in_set_1 = np.zeros(T, dtype=bool)
        in_set_0 = np.zeros(T, dtype=bool)
        q1_trace = np.zeros(T, dtype=np.float64)
        q0_trace = np.zeros(T, dtype=np.float64)
        alpha1_trace = np.zeros(T, dtype=np.float64)

        b_total = self.b_drift + self.b_inflight + self.b_hedge
        pending_probs: deque[float] = deque(maxlen=max(delay, 1))
        drift_shifts = np.zeros(T, dtype=np.float64)
        inflight_shifts = np.zeros(T, dtype=np.float64)
        hedge_shifts = np.zeros(T, dtype=np.float64)

        for t in range(T):
            # 1. Process newly revealed delayed label at t - delay - 1
            rev_idx = t - delay - 1
            if rev_idx >= 0:
                if test_labels[rev_idx] == 1:
                    r_rev = float(1.0 - test_probs[rev_idx])
                    err_master = 0.0 if in_set_1[rev_idx] else 1.0
                    # Update multi-expert Hedge weights on revealed minority pinball loss
                    if K > 1:
                        losses = np.array(
                            [_pinball_loss(q_hist_k[rev_idx, k], r_rev, alpha) for k in range(K)],
                            dtype=np.float64,
                        )
                        weights_k *= np.exp(-self.eta * losses)
                        weights_k /= max(float(np.sum(weights_k)), 1e-12)
                        weights_k = (1.0 - self.fixed_share) * weights_k + self.fixed_share / K
                        for k, g in enumerate(self.gammas):
                            err_k = 0.0 if r_rev <= q_hist_k[rev_idx, k] else 1.0
                            alphas_k[k] = float(np.clip(alphas_k[k] + g * (alpha - err_k), -0.5, 1.5))

                    # Exact constant-gain integral state guaranteeing Theorem 2 telescoping identity
                    alpha1_master = alpha1_master + self.gamma0 * (alpha - err_master)
                    pos_buf.append(r_rev)
                else:
                    err0 = 0.0 if in_set_0[rev_idx] else 1.0
                    alpha0_t = alpha0_t + 0.02 * (alpha0 - err0)
                    neg_buf.append(float(test_probs[rev_idx]))

            # 2. Label-free fast covariate/score-shift proportional-derivative signal (strictly causal: uses x_t score)
            p_t = float(test_probs[t])
            prev_ewma_f = ewma_f
            ewma_f = (1.0 - self.ewma_fast) * ewma_f + self.ewma_fast * p_t
            ewma_s = (1.0 - self.ewma_slow) * ewma_s + self.ewma_slow * p_t

            # Downward score shift (model outputs systematically LOWER probs under concept shift like Elliptic step 43)
            # or sudden collapse widens safety threshold q1 (reduces effective alpha)
            z_level = (ewma_s - ewma_f) / cal_p_std          # > 0 when recent probs drop below slow baseline
            z_deriv = (prev_ewma_f - ewma_f) / cal_p_std     # > 0 during sudden probability collapse
            raw_drift = 0.65 * z_level + 0.35 * z_deriv
            # Bounded in [-b_drift, +b_drift]; positive u_drift tightens alpha_eff (raises q1 for safety)
            u_drift = float(self.b_drift * np.tanh(raw_drift)) if self.b_drift > 0.0 else 0.0
            drift_shifts[t] = u_drift

            # 3. In-flight delay compensation: when delay > 0 and expected positive mass in pending window spikes
            if self.b_inflight > 0.0 and delay > 0 and len(pending_probs) > 0:
                pending_mass = float(np.sum(pending_probs))
                expected_baseline = max(cal_prev * len(pending_probs), 1e-3)
                surge_ratio = (pending_mass - expected_baseline) / max(expected_baseline, 0.25)
                u_inflight = float(self.b_inflight * max(0.0, np.tanh(0.5 * surge_ratio)))
            else:
                u_inflight = 0.0
            inflight_shifts[t] = u_inflight

            # 4. Bounded multi-expert Hedge proportional correction (tracks optimal step-size expert)
            if self.b_hedge > 0.0 and K > 1:
                alpha_hedge = float(np.dot(weights_k, alphas_k))
                # Positive u_hedge reduces alpha_eff when experts demand tighter protection than master state
                u_hedge = float(np.clip(alpha1_master - alpha_hedge, -self.b_hedge, self.b_hedge))
            else:
                u_hedge = 0.0
            hedge_shifts[t] = u_hedge

            # 5. Compute exponentially-decayed class-1 conformal quantile with strict saturation boundaries
            p_arr = np.asarray(pos_buf, dtype=np.float64)
            w_p = self.rho_mem ** np.arange(len(p_arr) - 1, -1, -1, dtype=np.float64)

            # Record expert candidate quantiles for Hedge loss tracking
            for k in range(K):
                ak_eff = alphas_k[k] - u_drift - u_inflight
                if ak_eff <= 0.0:
                    q_hist_k[t, k] = 1.0
                elif ak_eff >= 1.0:
                    q_hist_k[t, k] = -1e-9
                else:
                    q_hist_k[t, k] = _weighted_quantile(p_arr, w_p, 1.0 - ak_eff)

            # Master effective risk level strictly satisfies Theorem 2 saturation bounds:
            # if alpha1_master <= -b_total => alpha_eff <= 0 => q1 = 1.0 => e_t^(1) = 0 ALWAYS
            # if alpha1_master >= 1 + b_total => alpha_eff >= 1 => q1 = -1e-9 => e_t^(1) = 1 ALWAYS
            alpha_eff = alpha1_master - u_drift - u_inflight - u_hedge
            if alpha_eff <= 0.0:
                q1 = 1.0
            elif alpha_eff >= 1.0:
                q1 = -1e-9
            else:
                q1 = _weighted_quantile(p_arr, w_p, 1.0 - alpha_eff)

            # Class-0 threshold for three-zone abstention
            n_arr = np.asarray(neg_buf, dtype=np.float64)
            w_n = self.rho_mem ** np.arange(len(n_arr) - 1, -1, -1, dtype=np.float64)
            if alpha0_t <= 0.0:
                q0 = 1.0
            elif alpha0_t >= 1.0:
                q0 = -1e-9
            else:
                q0 = _weighted_quantile(n_arr, w_n, 1.0 - alpha0_t)

            alpha1_trace[t] = alpha1_master
            q1_trace[t] = q1
            q0_trace[t] = q0
            in_set_1[t] = (1.0 - p_t) <= q1
            in_set_0[t] = p_t <= q0

            if delay > 0:
                pending_probs.append(p_t)

        return ConformalResult(
            name=self.name,
            alpha_target=alpha,
            delay=delay,
            in_set_1=in_set_1,
            in_set_0=in_set_0,
            zone=_zones_from_sets(in_set_0, in_set_1),
            q1_trace=q1_trace,
            q0_trace=q0_trace,
            alpha1_trace=alpha1_trace,
            meta={
                "gamma0": self.gamma0,
                "b_total": b_total,
                "gamma_min": float(min(self.gammas)),
                "gamma_max": float(max(self.gammas)),
                "mean_abs_u_drift": float(np.mean(np.abs(drift_shifts))),
                "mean_u_inflight": float(np.mean(inflight_shifts)),
                "mean_abs_u_hedge": float(np.mean(np.abs(hedge_shifts))),
                "final_expert_weights_max": float(np.max(weights_k)),
            },
        )


def build_all_controllers(include_ablations: bool = True) -> List[BaseConformalController]:
    """Instantiate the full SOTA baseline suite + DARC-PID (+ optional ablations)."""
    ctrls: List[BaseConformalController] = [
        UncalibratedThresholdController(threshold=0.5, name="Uncalibrated-0.5"),
        StaticSplitCP(),
        StaticMondrianCP(),
        NexCPController(rho=0.99),
        MarginalACIController(gamma=0.02),
        ConformalPIDController(lr=0.02, ki=0.05),
        MinorityACIController(gamma=0.05),
        DtACIMinorityController(),
        DARCPIDController(name="DARC-PID (Ours)"),
    ]
    if include_ablations:
        ctrls.extend(
            [
                DARCPIDController(use_drift_coupling=False, name="DARC-PID w/o Drift"),
                DARCPIDController(use_inflight_comp=False, name="DARC-PID w/o InFlight"),
                DARCPIDController(use_multi_expert=False, name="DARC-PID w/o MultiExpert"),
            ]
        )
    return ctrls
