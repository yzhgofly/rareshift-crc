"""Fast unit tests for DARC-PID controllers, Theorems 1-3, metrics, and leakage harness."""

from __future__ import annotations

import numpy as np
from sklearn.linear_model import LogisticRegression

from rareshift import (
    DARCPIDController,
    build_all_controllers,
    evaluate_conformal_stream,
    friedman_nemenyi_summary,
    verify_theorem1_marginal_collapse,
    verify_theorem2_delayed_fnr_bound,
    verify_theorem3_smote_leakage_inflation,
)
from rareshift.leakage import run_leakage_audit


def test_theorem1_marginal_collapse_holds() -> None:
    rows = verify_theorem1_marginal_collapse(prevalences=(0.01, 0.03), alpha=0.10, T=1500, seed=42)
    for r in rows:
        # Marginal ACI maintains ~0.10 marginal error while collapsing minority FNR well above alpha
        assert r["marginal_aci_marginal_err"] <= 0.14
        assert r["marginal_aci_fnr"] > 0.40
        # DARC-PID keeps minority FNR near target alpha=0.10
        assert abs(r["darc_pid_fnr"] - 0.10) <= 0.18


def test_theorem2_exact_deterministic_delay_bound() -> None:
    rows = verify_theorem2_delayed_fnr_bound(delays=(0, 5, 15, 30), alpha=0.10, gamma0=0.05, T=3000, seed=99)
    for r in rows:
        assert r["bound_satisfied"], f"Theorem 2 bound violated for delay={r['delay']}: {r}"
        assert r["min_alpha1_state"] >= r["theoretical_state_lo"] - 1e-9
        assert r["max_alpha1_state"] <= r["theoretical_state_hi"] + 1e-9


def test_theorem3_smote_leakage_inflation() -> None:
    rows = verify_theorem3_smote_leakage_inflation(rhos=(0.0, 0.90), n_steps=600, seed=7)
    r_high = rows[-1]
    assert r_high["leaky_presplit_smote_prauc"] > r_high["clean_temporal_prauc"] + 0.30


def test_all_controllers_and_friedman_pipeline() -> None:
    rng = np.random.default_rng(11)
    cal_y = (rng.random(400) < 0.08).astype(np.int32)
    cal_p = np.clip(np.where(cal_y == 1, rng.beta(3, 2, 400), rng.beta(1, 9, 400)), 1e-4, 1 - 1e-4)
    test_y = (rng.random(800) < 0.08).astype(np.int32)
    test_p = np.clip(np.where(test_y == 1, rng.beta(2, 3, 800), rng.beta(1, 9, 800)), 1e-4, 1 - 1e-4)

    ctrls = build_all_controllers(include_ablations=True)
    assert len(ctrls) == 14
    for ctrl in ctrls:
        res = ctrl.run_stream(cal_p, cal_y, test_p, test_y, alpha=0.10, delay=5)
        metrics = evaluate_conformal_stream(test_y, res)
        assert 0.0 <= metrics["fnr"] <= 1.0
        assert 0.0 <= metrics["alarm_rate"] <= 1.0
        assert metrics["cost_r20"] >= 0.0

    # Also test stochastic time-varying bounded delay 0 <= tau_t <= 10
    d_sched = rng.integers(0, 11, size=len(test_y))
    res_st = DARCPIDController().run_stream(cal_p, cal_y, test_p, test_y, alpha=0.10, delay_schedule=d_sched)
    assert res_st.delay <= 10
    assert 0.0 <= evaluate_conformal_stream(test_y, res_st)["fnr"] <= 1.0

    # Friedman + Nemenyi sanity check
    mat = rng.random((6, 4))
    fn = friedman_nemenyi_summary(mat, ["A", "B", "C", "D"])
    assert fn["nemenyi_cd_005"] > 0.0


def test_leakage_audit_harness() -> None:
    rng = np.random.default_rng(5)
    X = rng.normal(size=(400, 6))
    y = (rng.random(400) < 0.10).astype(np.int32)
    audit = run_leakage_audit(
        X,
        y,
        model_factory=lambda s: LogisticRegression(class_weight="balanced", random_state=s),
        seed=5,
    )
    assert "inflation_summary" in audit
    assert "clean_temporal_cost_sensitive" in audit
