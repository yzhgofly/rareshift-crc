"""Phase 4 Unified Evaluation: Cross-Family (Tabular + Deep) Fusion, Full 12-Controller Sweeps,
Friedman/Nemenyi Statistical Significance, and Publication-Grade Vector Figures.

Reads:
  - Phase 1-2 Kaggle outputs (`out_phase12/`: manifest, theory, leakage audit, `oot_tabular/*.npz`)
  - Phase 3 Colab Pro GPU outputs (`out_phase3/`: `phase3_deep_results.json`, `oot_deep/*.npz`)

Produces:
  - `out_phase4/phase4_master_results.json` (all exact verified numbers for manuscript tables)
  - `out_phase4/fig1_theory_envelope.pdf` .. `fig6_ablation_friedman_cd.pdf` (+ `.png` previews)
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.linear_model import LogisticRegression

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rareshift.controllers import build_all_controllers
from rareshift.metrics import (
    evaluate_conformal_stream,
    evaluate_probabilistic_predictions,
    friedman_nemenyi_summary,
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.2,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)

PALETTE = {
    "DARC-PID (Ours)": "#0072B2",
    "DtACI-Minority": "#009E73",
    "Minority-ACI (Naive)": "#E69F00",
    "NexCP (rho=0.99)": "#CC79A7",
    "MondrianCP (Static)": "#56B4E9",
    "Conformal-PID (Marginal)": "#D55E00",
    "Marginal-ACI": "#A65628",
    "SplitCP (Marginal)": "#7F7F7F",
    "Uncalibrated-0.5": "#333333",
}


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def _fuse_tabular_and_deep(
    tab_npz: np.lib.npyio.NpzFile,
    deep_npz: np.lib.npyio.NpzFile,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Dict[str, Dict[str, float]]]]:
    """Build strictly causal Cross-Family Fusion (Tabular + Deep) per seed.

    Uses rank/logit-averaged ensemble of best calibrated tabular & deep families
    (weights strictly invariant to test labels: 0.50 Tabular-Fusion + 0.50 Deep-Ensemble in logit space,
    zero peeking into cal/test labels!).
    """
    y_cal = tab_npz["y_cal"]
    y_test = tab_npz["y_test"]

    tab_cal = tab_npz["CalibratedFusion_Tab_cal"] if "CalibratedFusion_Tab_cal" in tab_npz else tab_npz["LightGBM_cal"]
    tab_test = tab_npz["CalibratedFusion_Tab_test"] if "CalibratedFusion_Tab_test" in tab_npz else tab_npz["LightGBM_test"]
    deep_cal = deep_npz["DeepEnsemble_cal"]
    deep_test = deep_npz["DeepEnsemble_test"]

    n_seeds = min(tab_cal.shape[0], deep_cal.shape[0])
    # Equal-weight logit-space Bayesian log-odds pooling (strictly unsupervised w.r.t. cal/test!)
    fus_cal = 1.0 / (1.0 + np.exp(-0.5 * (_logit(tab_cal[:n_seeds]) + _logit(deep_cal[:n_seeds]))))
    fus_test = 1.0 / (1.0 + np.exp(-0.5 * (_logit(tab_test[:n_seeds]) + _logit(deep_test[:n_seeds]))))

    # Collect per-model discrimination & calibration summary
    model_summary: Dict[str, Dict[str, Dict[str, float]]] = {}
    all_pairs = []
    for k in tab_npz.files:
        if k.endswith("_test") and k != "y_test":
            mname = k[:-5].replace("_", "-")
            all_pairs.append((mname, tab_npz[k][:n_seeds]))
    for k in deep_npz.files:
        if k.endswith("_test") and k != "y_test":
            mname = k[:-5].replace("_", "-")
            all_pairs.append((mname, deep_npz[k][:n_seeds]))
    all_pairs.append(("RareShift-Fusion (Tab+Deep)", fus_test))

    for mname, arr in all_pairs:
        mets = [evaluate_probabilistic_predictions(y_test, arr[s]) for s in range(n_seeds)]
        model_summary[mname] = {
            km: {
                "mean": float(np.nanmean([x[km] for x in mets])),
                "std": float(np.nanstd([x[km] for x in mets])),
            }
            for km in ("auroc", "pr_auc", "brier", "ece")
        }

    return fus_cal.astype(np.float64), fus_test.astype(np.float64), model_summary


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_fig1_theory(theory: Dict[str, list], out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.5))

    # Panel A: Theorem 1 Marginal Collapse
    t1 = theory["theorem1_marginal_collapse"]
    pis = [r["prevalence"] * 100.0 for r in t1]
    ax = axes[0]
    ax.plot(pis, [r["marginal_aci_fnr"] for r in t1], "o-", color="#D55E00", lw=2, label="Marginal-ACI FNR")
    ax.plot(pis, [r["marginal_aci_marginal_err"] for r in t1], "s--", color="#7F7F7F", lw=1.6, label="Marginal-ACI Marginal Err")
    ax.plot(pis, [r["darc_pid_fnr"] for r in t1], "^-", color="#0072B2", lw=2.2, label="DARC-PID FNR (Ours)")
    ax.axhline(0.10, color="black", ls=":", lw=1.2, label=r"Target $\alpha=0.10$")
    ax.set_xlabel("Hazard Prevalence (%)")
    ax.set_ylabel("Error / Missed-Hazard Rate")
    ax.set_title("(a) Thm. 1: Rare-Event Collapse")
    ax.set_ylim(-0.02, 1.05)
    ax.legend(frameon=False, loc="right")

    # Panel B: Theorem 2 Exact Delayed Pathwise Bound
    t2 = theory["theorem2_delayed_fnr_bound"]
    taus = [r["delay"] for r in t2]
    ax = axes[1]
    ax.plot(taus, [r["theoretical_bound"] for r in t2], "s--", color="#000000", lw=1.8, label="Thm. 2 Deterministic Bound")
    ax.plot(taus, [r["empirical_abs_gap"] for r in t2], "o-", color="#0072B2", lw=2.2, label=r"DARC-PID Empirical $|\mathrm{FNR}_T - \alpha|$")
    ax.fill_between(taus, 0, [r["theoretical_bound"] for r in t2], color="#0072B2", alpha=0.10)
    ax.set_xlabel(r"Operational Label Delay $\tau_{\max}$ (steps)")
    ax.set_ylabel(r"Absolute FNR Deviation $|\mathrm{FNR}_T - \alpha|$")
    ax.set_title("(b) Thm. 2: Delayed Pathwise Guarantee")
    ax.legend(frameon=False, loc="upper left")

    # Panel C: Theorem 3 SMOTE Leakage Inflation
    t3 = theory["theorem3_smote_leakage_inflation"]
    rhos = [r["rho"] for r in t3]
    ax = axes[2]
    ax.plot(rhos, [r["leaky_presplit_smote_prauc"] for r in t3], "o-", color="#D55E00", lw=2.2, label="Pre-Split SMOTE + RandCV (Leaky)")
    ax.plot(rhos, [r["clean_temporal_prauc"] for r in t3], "^-", color="#009E73", lw=2.2, label="Clean Chronological Holdout")
    ax.axhline(0.05, color="black", ls=":", lw=1.2, label="True Null-Signal Prevalence")
    ax.set_xlabel(r"Temporal Autocorrelation $\rho$")
    ax.set_ylabel("Apparent PR-AUC (Null Signal)")
    ax.set_title("(c) Thm. 3: Autocorrelated SMOTE Inflation")
    ax.set_ylim(0.0, 1.05)
    ax.legend(frameon=False, loc="center left")

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig1_theory_envelope")


def plot_fig2_leakage(leakage: Dict[str, dict], out_dir: Path) -> None:
    keys = [k for k, v in leakage.items() if "clean_temporal_cost_sensitive" in v]
    if not keys:
        return
    labels = [k.replace("_", "\n") for k in keys]
    x = np.arange(len(keys))
    w = 0.20

    clean = [leakage[k]["clean_temporal_cost_sensitive"]["pr_auc"] for k in keys]
    infold = [leakage[k]["clean_temporal_infold_smote"]["pr_auc"] for k in keys]
    randcv = [leakage[k]["leaky_random_cv_no_smote"]["pr_auc"] for k in keys]
    presm = [leakage[k]["leaky_presplit_smote_random_cv"]["pr_auc"] for k in keys]

    fig, ax = plt.subplots(figsize=(10.5, 4.0))
    ax.bar(x - 1.5 * w, presm, w, label="Pre-Split SMOTE + RandCV (Leaky)", color="#D55E00")
    ax.bar(x - 0.5 * w, randcv, w, label="Random K-Fold CV (Temporal Leak)", color="#E69F00")
    ax.bar(x + 0.5 * w, infold, w, label="Chronological + In-Fold SMOTE", color="#56B4E9")
    ax.bar(x + 1.5 * w, clean, w, label="Chronological Cost-Sensitive (Clean)", color="#0072B2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.08)
    ax.set_title("Four-Axis Data Leakage Audit Across Real-World Safety-Critical Benchmarks")
    ax.legend(frameon=False, ncol=2, loc="upper right")
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_leakage_audit")


def plot_fig3_fnr_delay(master_conf: Dict[str, dict], out_dir: Path) -> None:
    keys = list(master_conf.keys())
    methods = [
        "SplitCP (Marginal)",
        "Marginal-ACI",
        "Conformal-PID (Marginal)",
        "MondrianCP (Static)",
        "NexCP (rho=0.99)",
        "Minority-ACI (Naive)",
        "DtACI-Minority",
        "DARC-PID (Ours)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.2))
    regimes = [("zero", "No Delay (tau = 0)"), ("default", "Operational Delay (tau = tau_def)"), ("double", "Severe Delay (tau = 2*tau_def)")]

    # Panel A: Mean Minority FNR across all domains by delay regime at alpha=0.10
    ax = axes[0]
    x = np.arange(len(regimes))
    for m in methods:
        vals = []
        for rkey, _ in regimes:
            arr = [master_conf[k][rkey]["a10"][m]["fnr"]["mean"] for k in keys if rkey in master_conf[k] and m in master_conf[k][rkey]["a10"]]
            vals.append(float(np.nanmean(arr)) if arr else np.nan)
        lw = 2.6 if m == "DARC-PID (Ours)" else 1.5
        mk = "o" if m == "DARC-PID (Ours)" else "s"
        ax.plot(x, vals, marker=mk, lw=lw, color=PALETTE.get(m, "#444444"), label=m)
    ax.axhline(0.10, color="black", ls="--", lw=1.3, label=r"Target $\alpha=0.10$")
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in regimes])
    ax.set_ylabel("Cross-Domain Mean Minority FNR")
    ax.set_title(r"(a) Minority FNR vs. Operational Delay ($\alpha=0.10$)")
    ax.legend(frameon=False, fontsize=7.6, ncol=2, loc="upper left")

    # Panel B: Per-dataset Minority FNR at Operational Delay (tau = tau_def, alpha = 0.10)
    ax = axes[1]
    xd = np.arange(len(keys))
    w = 0.18
    show_m = ["Marginal-ACI", "MondrianCP (Static)", "Minority-ACI (Naive)", "DARC-PID (Ours)"]
    for idx, m in enumerate(show_m):
        vals = [master_conf[k]["default"]["a10"][m]["fnr"]["mean"] for k in keys]
        ax.bar(xd + (idx - 1.5) * w, vals, w, color=PALETTE.get(m, "#444444"), label=m)
    ax.axhline(0.10, color="black", ls="--", lw=1.3)
    ax.set_xticks(xd)
    ax.set_xticklabels([k.replace("_", "\n") for k in keys], fontsize=7.8)
    ax.set_ylabel(r"Minority FNR ($\tau = \tau_{\mathrm{def}}$)")
    ax.set_title(r"(b) Per-Domain Delayed Minority FNR ($\alpha=0.10$)")
    ax.legend(frameon=False, fontsize=8.0, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig3_conformal_fnr_delay")


def plot_fig4_regime_trace(traces: Dict[str, dict], out_dir: Path) -> None:
    show_keys = [k for k in ("elliptic_btc", "usgs_seismicity", "cmapss_fd002") if k in traces][:2]
    if not show_keys:
        show_keys = list(traces.keys())[:2]
    if not show_keys:
        return

    fig, axes = plt.subplots(len(show_keys), 1, figsize=(10.5, 3.2 * len(show_keys)))
    if len(show_keys) == 1:
        axes = [axes]

    for ax, k in zip(axes, show_keys):
        tr = traces[k]
        for m in ("Marginal-ACI", "MondrianCP (Static)", "Minority-ACI (Naive)", "DARC-PID (Ours)"):
            if m in tr:
                y_roll = tr[m]["rolling_fnr"]
                pos_x = np.arange(1, len(y_roll) + 1)
                lw = 2.4 if m == "DARC-PID (Ours)" else 1.4
                ax.plot(pos_x, y_roll, lw=lw, color=PALETTE.get(m, "#444444"), label=m)
        ax.axhline(0.10, color="black", ls="--", lw=1.2, label=r"Target $\alpha=0.10$")
        ax.set_xlabel("Chronological Positive Hazard Event Index")
        ax.set_ylabel("Rolling 20-Event FNR")
        ax.set_title(f"Real-Time Streaming FNR Adaptation Under Distribution Shift: {k} (delay={tr['delay']})")
        ax.set_ylim(-0.02, 1.02)
        ax.legend(frameon=False, ncol=3, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig4_regime_shock_trace")


def plot_fig5_cost_pareto(master_conf: Dict[str, dict], out_dir: Path) -> None:
    keys = list(master_conf.keys())
    methods = [
        "Uncalibrated-0.5",
        "SplitCP (Marginal)",
        "Marginal-ACI",
        "Conformal-PID (Marginal)",
        "MondrianCP (Static)",
        "NexCP (rho=0.99)",
        "Minority-ACI (Naive)",
        "DtACI-Minority",
        "DARC-PID (Ours)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.0))

    # Panel A: Pareto (Mean FNR Excess vs Safe-Cleared Production Rate at default delay, alpha=0.10)
    ax = axes[0]
    for m in methods:
        fnr_m = float(np.nanmean([master_conf[k]["default"]["a10"][m]["fnr"]["mean"] for k in keys]))
        safe_m = float(np.nanmean([master_conf[k]["default"]["a10"][m]["safe_cleared_rate"]["mean"] for k in keys]))
        sz = 120 if m == "DARC-PID (Ours)" else 60
        mk = "*" if m == "DARC-PID (Ours)" else "o"
        ax.scatter(fnr_m, safe_m * 100.0, s=sz, marker=mk, color=PALETTE.get(m, "#444444"), label=m, zorder=5)
    ax.axvline(0.10, color="black", ls="--", lw=1.2)
    ax.set_xlabel("Cross-Domain Mean Minority FNR (Lower = Safer)")
    ax.set_ylabel("Safe-Cleared Production Rate (%) (Higher = Efficient)")
    ax.set_title(r"(a) Safety-Efficiency Frontier ($\tau=\tau_{\mathrm{def}}, \alpha=0.10$)")
    ax.legend(frameon=False, fontsize=7.5, loc="lower right")

    # Panel B: Relative Asymmetric Risk Cost across Severity Ratios C_FN/C_FP in {20, 50, 100}
    ax = axes[1]
    ratios = [("cost_r20", "20:1"), ("cost_r50", "50:1"), ("cost_r100", "100:1")]
    xr = np.arange(len(ratios))
    show_m = ["Uncalibrated-0.5", "Marginal-ACI", "MondrianCP (Static)", "Minority-ACI (Naive)", "DARC-PID (Ours)"]
    w = 0.16
    for idx, m in enumerate(show_m):
        # Normalize cost per dataset by Uncalibrated-0.5 cost so domains are commensurable
        norm_costs = []
        for ck, _ in ratios:
            rel = []
            for k in keys:
                base = master_conf[k]["default"]["a10"]["Uncalibrated-0.5"][ck]["mean"]
                val = master_conf[k]["default"]["a10"][m][ck]["mean"]
                if base > 1e-9:
                    rel.append(val / base)
            norm_costs.append(float(np.nanmean(rel)))
        ax.bar(xr + (idx - 2.0) * w, norm_costs, w, color=PALETTE.get(m, "#444444"), label=m)
    ax.axhline(1.0, color="black", ls=":", lw=1.0)
    ax.set_xticks(xr)
    ax.set_xticklabels([r[1] for r in ratios])
    ax.set_xlabel(r"Asymmetric Severity Ratio $C_{\mathrm{FN}} / C_{\mathrm{FP}}$")
    ax.set_ylabel("Normalized Expected Risk Cost (vs. Uncalibrated)")
    ax.set_title("(b) Three-Zone Asymmetric Operational Risk Cost")
    ax.legend(frameon=False, fontsize=7.8, loc="upper right")

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig5_cost_efficiency_pareto")


def plot_fig6_ablation_cd(master_conf: Dict[str, dict], friedman_cost: Dict[str, object], out_dir: Path) -> None:
    keys = list(master_conf.keys())
    abls = ["DARC-PID (Ours)", "DARC-PID w/o Drift", "DARC-PID w/o InFlight", "DARC-PID w/o MultiExpert"]
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.0))

    # Panel A: Ablation on Worst-Burst FNR & FNR Excess across domains
    ax = axes[0]
    x = np.arange(len(abls))
    fnr_exc = [float(np.nanmean([master_conf[k]["default"]["a10"][m]["fnr_excess"]["mean"] for k in keys])) for m in abls]
    burst = [float(np.nanmean([master_conf[k]["default"]["a10"][m]["worst_burst_fnr"]["mean"] for k in keys])) for m in abls]
    w = 0.34
    ax.bar(x - w / 2, fnr_exc, w, label="Mean FNR Excess max(0, FNR-alpha)", color="#0072B2")
    ax.bar(x + w / 2, burst, w, label="Mean Worst 20-Event Burst FNR", color="#E69F00")
    ax.set_xticks(x)
    ax.set_xticklabels(["Full\nDARC-PID", "w/o Drift\nCoupling", "w/o InFlight\nComp.", "w/o Multi-\nExpert"], fontsize=8.5)
    ax.set_ylabel("Risk Metric (Lower is Better)")
    ax.set_title("(a) DARC-PID Component Ablation")
    ax.legend(frameon=False, loc="upper left")

    # Panel B: Friedman-Nemenyi Average Rank Diagram (Asymmetric Cost r=50)
    ax = axes[1]
    ranks_dict: Dict[str, float] = friedman_cost["avg_ranks"]  # type: ignore[assignment]
    sorted_items = sorted(ranks_dict.items(), key=lambda kv: kv[1])
    names = [kv[0] for kv in sorted_items]
    vals = [kv[1] for kv in sorted_items]
    colors = [PALETTE.get(n, "#555555") for n in names]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color=colors, alpha=0.88)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.set_xlabel("Average Rank across Domains (Lower = Better)")
    cd = float(friedman_cost["nemenyi_cd_005"])
    p_val = float(friedman_cost["friedman_p"])
    ax.set_title(f"(b) Friedman-Nemenyi Ranks (p={p_val:.2e}, CD={cd:.2f})")
    # Mark CD bar from best method
    best_r = vals[0]
    ax.plot([best_r, best_r + cd], [-0.45, -0.45], color="black", lw=2.2)
    ax.text(best_r + cd / 2.0, -0.58, f"CD={cd:.2f}", ha="center", va="bottom", fontsize=8.0)

    fig.tight_layout()
    _save_fig(fig, out_dir, "fig6_ablation_friedman_cd")


def main() -> None:
    t0 = time.time()
    p12_dir = Path(os.environ.get("RARESHIFT_P12", "./out_phase12"))
    p3_dir = Path(os.environ.get("RARESHIFT_P3", "./out_phase3"))
    out_dir = Path(os.environ.get("RARESHIFT_P4", "./out_phase4"))
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest = json.loads((p12_dir / "phase1_dataset_manifest.json").read_text(encoding="utf-8"))
    theory = json.loads((p12_dir / "phase1_theory_verification.json").read_text(encoding="utf-8"))
    leakage = json.loads((p12_dir / "phase2_leakage_audit.json").read_text(encoding="utf-8"))

    controllers = build_all_controllers(include_ablations=True)
    alphas = [0.05, 0.10, 0.15, 0.20]

    master_models: Dict[str, object] = {}
    master_conf: Dict[str, dict] = {}
    traces: Dict[str, dict] = {}

    ok_keys = [k for k, v in manifest.items() if v.get("status") == "OK"]
    for key in ok_keys:
        tab_path = p12_dir / "oot_tabular" / f"{key}_tabular_oot.npz"
        deep_path = p3_dir / "oot_deep" / f"{key}_deep_oot.npz"
        if not tab_path.exists():
            continue
        tab_npz = np.load(tab_path)
        y_ca = tab_npz["y_cal"]
        y_te = tab_npz["y_test"]

        if deep_path.exists():
            deep_npz = np.load(deep_path)
            fus_cal, fus_test, mod_sum = _fuse_tabular_and_deep(tab_npz, deep_npz)
            backbone_label = "RareShift-Fusion (Tab+Deep)"
        else:
            fus_cal = tab_npz["CalibratedFusion_Tab_cal"]
            fus_test = tab_npz["CalibratedFusion_Tab_test"]
            mod_sum = {}
            backbone_label = "CalibratedFusion-Tab"

        master_models[key] = {"backbone": backbone_label, "models": mod_sum}
        def_delay = int(manifest[key]["default_delay"])
        regimes = {"zero": 0, "default": def_delay, "double": def_delay * 2}
        master_conf[key] = {}

        for rkey, tau in regimes.items():
            master_conf[key][rkey] = {}
            for alpha in alphas:
                ak = f"a{int(round(alpha * 100)):02d}"
                master_conf[key][rkey][ak] = {}
                for ctrl in controllers:
                    s_runs = []
                    for s in range(fus_cal.shape[0]):
                        res = ctrl.run_stream(fus_cal[s], y_ca, fus_test[s], y_te, alpha=alpha, delay=tau)
                        s_runs.append(evaluate_conformal_stream(y_te, res))
                        # Save seed-0 chronological rolling-20-event FNR trace for Fig 4
                        if s == 0 and rkey == "default" and ak == "a10" and ctrl.name in (
                            "Marginal-ACI",
                            "MondrianCP (Static)",
                            "Minority-ACI (Naive)",
                            "DARC-PID (Ours)",
                        ):
                            pos_errs = (~res.in_set_1[y_te == 1]).astype(np.float64)
                            w_pos = min(20, max(5, len(pos_errs) // 4))
                            if len(pos_errs) >= w_pos:
                                cs = np.cumsum(np.insert(pos_errs, 0, 0.0))
                                roll = (cs[w_pos:] - cs[:-w_pos]) / float(w_pos)
                            else:
                                roll = pos_errs
                            traces.setdefault(key, {"delay": tau})[ctrl.name] = {"rolling_fnr": roll.tolist()}

                    master_conf[key][rkey][ak][ctrl.name] = {
                        kc: {
                            "mean": float(np.nanmean([x[kc] for x in s_runs])),
                            "std": float(np.nanstd([x[kc] for x in s_runs])),
                        }
                        for kc in (
                            "fnr",
                            "fnr_gap",
                            "fnr_excess",
                            "worst_burst_fnr",
                            "marginal_err",
                            "alarm_rate",
                            "safe_cleared_rate",
                            "monitor_rate",
                            "evacuate_rate",
                            "cost_r5",
                            "cost_r20",
                            "cost_r50",
                            "cost_r100",
                        )
                    }

    # Friedman + Nemenyi across all datasets (and all 3 delay regimes x datasets as blocks) for 9 main controllers
    main_methods = [
        "Uncalibrated-0.5",
        "SplitCP (Marginal)",
        "MondrianCP (Static)",
        "NexCP (rho=0.99)",
        "Marginal-ACI",
        "Conformal-PID (Marginal)",
        "Minority-ACI (Naive)",
        "Interleaved-Delay-ACI",
        "AgACI-Minority",
        "DtACI-Minority",
        "DARC-PID (Ours)",
    ]
    rows_cost50 = []
    rows_fnr_exc = []
    for k in master_conf:
        for rkey in ("zero", "default", "double"):
            rows_cost50.append([master_conf[k][rkey]["a10"][m]["cost_r50"]["mean"] for m in main_methods])
            rows_fnr_exc.append([master_conf[k][rkey]["a10"][m]["fnr_excess"]["mean"] for m in main_methods])

    friedman_cost50 = friedman_nemenyi_summary(np.asarray(rows_cost50), main_methods, lower_is_better=True)
    friedman_fnr_exc = friedman_nemenyi_summary(np.asarray(rows_fnr_exc), main_methods, lower_is_better=True)

    # Extra Reviewer-Proofing Audits: Stochastic Time-Varying Delay, Hyperparameter Robustness, & Per-Step Latency
    from rareshift.controllers import DARCPIDController
    rng_st = np.random.default_rng(2026)
    stochastic_delay_res: Dict[str, dict] = {}
    latency_us: Dict[str, float] = {}
    hparam_grid: Dict[str, dict] = {}

    for key in ok_keys:
        tab_path = p12_dir / "oot_tabular" / f"{key}_tabular_oot.npz"
        deep_path = p3_dir / "oot_deep" / f"{key}_deep_oot.npz"
        if not tab_path.exists():
            continue
        tab_npz = np.load(tab_path)
        y_ca, y_te = tab_npz["y_cal"], tab_npz["y_test"]
        if deep_path.exists():
            fus_cal, fus_test, _ = _fuse_tabular_and_deep(tab_npz, np.load(deep_path))
        else:
            fus_cal, fus_test = tab_npz["CalibratedFusion_Tab_cal"], tab_npz["CalibratedFusion_Tab_test"]

        tau_max = max(int(manifest[key]["default_delay"]) * 2, 2)
        d_sched = rng_st.integers(0, tau_max + 1, size=len(y_te))
        t_lat = time.perf_counter()
        res_st = DARCPIDController().run_stream(fus_cal[0], y_ca, fus_test[0], y_te, alpha=0.10, delay_schedule=d_sched)
        dt_s = time.perf_counter() - t_lat
        latency_us[key] = float(dt_s * 1e6 / max(len(y_te), 1))
        m_st = evaluate_conformal_stream(y_te, res_st)
        n_pos_te = max(int(np.sum(y_te == 1)), 1)
        b_tot = float(res_st.meta["b_total"])
        thm2_bnd = (1.0 + b_tot) / (0.05 * n_pos_te) + (2.0 * tau_max + 1.0) / n_pos_te
        stochastic_delay_res[key] = {
            "tau_max": int(tau_max),
            "fnr": float(m_st["fnr"]),
            "abs_gap": float(abs(m_st["fnr"] - 0.10)),
            "thm2_bound": float(thm2_bnd),
            "bound_satisfied": bool(abs(m_st["fnr"] - 0.10) <= thm2_bnd + 1e-12),
            "alarm_rate": float(m_st["alarm_rate"]),
            "cost_r50": float(m_st["cost_r50"]),
        }

        # Hyperparameter grid on representative high-drift domains
        if key in ("cmapss_fd002", "elliptic_btc", "ptbxl_ecg"):
            hparam_grid[key] = {}
            def_d = int(manifest[key]["default_delay"])
            for g0 in (0.02, 0.05, 0.10):
                for bd in (0.04, 0.08, 0.12):
                    r_hp = DARCPIDController(gamma0=g0, b_drift=bd).run_stream(fus_cal[0], y_ca, fus_test[0], y_te, alpha=0.10, delay=def_d)
                    m_hp = evaluate_conformal_stream(y_te, r_hp)
                    hparam_grid[key][f"g{g0}_b{bd}"] = {"fnr": float(m_hp["fnr"]), "cost_r50": float(m_hp["cost_r50"]), "alarm_rate": float(m_hp["alarm_rate"])}

    master_out = {
        "n_domains": len(master_conf),
        "domains": list(master_conf.keys()),
        "models": master_models,
        "conformal": master_conf,
        "friedman_cost_r50": friedman_cost50,
        "friedman_fnr_excess": friedman_fnr_exc,
        "stochastic_delay": stochastic_delay_res,
        "latency_us_per_step": latency_us,
        "hparam_robustness": hparam_grid,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (out_dir / "phase4_master_results.json").write_text(json.dumps(master_out, indent=2), encoding="utf-8")

    # Render all 6 publication-grade figures
    plot_fig1_theory(theory, out_dir)
    plot_fig2_leakage(leakage, out_dir)
    plot_fig3_fnr_delay(master_conf, out_dir)
    plot_fig4_regime_trace(traces, out_dir)
    plot_fig5_cost_pareto(master_conf, out_dir)
    plot_fig6_ablation_cd(master_conf, friedman_cost50, out_dir)
    print(f"=== PHASE 4 COMPLETE ({len(master_conf)} domains, 6 vector figures) in {time.time()-t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
