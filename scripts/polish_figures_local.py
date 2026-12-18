"""Polish Figures 1-6 (zero label/legend overlap, high-DPI publication styling) from saved Phase 1-4 outputs."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rareshift.controllers import (
    DARCPIDController,
    MarginalACIController,
    MinorityACIController,
    StaticMondrianCP,
)

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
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
    "AgACI-Minority": "#33A02C",
    "Interleaved-Delay-ACI": "#6A3D9A",
    "Minority-ACI (Naive)": "#E69F00",
    "NexCP (rho=0.99)": "#CC79A7",
    "MondrianCP (Static)": "#56B4E9",
    "Conformal-PID (Marginal)": "#D55E00",
    "Marginal-ACI": "#A65628",
    "SplitCP (Marginal)": "#7F7F7F",
    "Uncalibrated-0.5": "#333333",
}

DOMAIN_LABELS = {
    "cmapss_fd002": "C-MAPSS\nFD002",
    "ptbxl_ecg": "PTB-XL\nECG",
    "elliptic_btc": "Elliptic\nBTC",
    "skab_cps": "SKAB\nCPS",
    "psm_cloud": "eBay PSM\nCloud",
    "usgs_seismicity": "USGS\nSeismic",
    "uci_seismic_bumps": "UCI Mine\nBumps",
}


def _save(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    fig.savefig(out_dir / f"{stem}.pdf", bbox_inches="tight")
    fig.savefig(out_dir / f"{stem}.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def plot_fig2_leakage(leakage: Dict[str, dict], out_dir: Path) -> None:
    keys = [k for k, v in leakage.items() if "clean_temporal_cost_sensitive" in v]
    labels = [DOMAIN_LABELS.get(k, k) for k in keys]
    x = np.arange(len(keys))
    w = 0.20

    presm = [leakage[k]["leaky_presplit_smote_random_cv"]["pr_auc"] for k in keys]
    randcv = [leakage[k]["leaky_random_cv_no_smote"]["pr_auc"] for k in keys]
    infold = [leakage[k]["clean_temporal_infold_smote"]["pr_auc"] for k in keys]
    clean = [leakage[k]["clean_temporal_cost_sensitive"]["pr_auc"] for k in keys]

    fig, ax = plt.subplots(figsize=(10.5, 4.1))
    ax.bar(x - 1.5 * w, presm, w, label="Pre-Split SMOTE + RandCV (Leaky)", color="#D55E00")
    ax.bar(x - 0.5 * w, randcv, w, label="Random K-Fold CV (Temporal Leak)", color="#E69F00")
    ax.bar(x + 0.5 * w, infold, w, label="Chronological + In-Fold SMOTE", color="#56B4E9")
    ax.bar(x + 1.5 * w, clean, w, label="Chronological Cost-Sensitive (Clean)", color="#0072B2")
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("PR-AUC")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.set_title("Four-Axis Data Leakage Audit Across Real-World Safety-Critical Benchmarks", pad=30)
    ax.legend(frameon=False, ncol=4, loc="upper center", bbox_to_anchor=(0.5, 1.11), fontsize=8.1)
    fig.tight_layout()
    _save(fig, out_dir, "fig2_leakage_audit")


def plot_fig3_fnr_delay(master_conf: Dict[str, dict], out_dir: Path) -> None:
    keys = list(master_conf.keys())
    methods = [
        "SplitCP (Marginal)",
        "Conformal-PID (Marginal)",
        "Marginal-ACI",
        "NexCP (rho=0.99)",
        "MondrianCP (Static)",
        "Minority-ACI (Naive)",
        "Interleaved-Delay-ACI",
        "DtACI-Minority",
        "DARC-PID (Ours)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.5))
    regimes = [
        ("zero", r"No Delay ($\tau = 0$)"),
        ("default", r"Operational ($\tau = \tau_{\mathrm{def}}$)"),
        ("double", r"Severe ($\tau = 2\tau_{\mathrm{def}}$)"),
    ]

    ax = axes[0]
    x = np.arange(len(regimes))
    for m in methods:
        vals = [
            float(np.nanmean([master_conf[k][rkey]["a10"][m]["fnr"]["mean"] for k in keys]))
            for rkey, _ in regimes
        ]
        lw = 2.6 if m == "DARC-PID (Ours)" else 1.5
        mk = "o" if m == "DARC-PID (Ours)" else "s"
        ax.plot(x, vals, marker=mk, lw=lw, color=PALETTE.get(m, "#444444"), label=m)
    ax.axhline(0.10, color="black", ls="--", lw=1.3, label=r"Target $\alpha=0.10$")
    ax.set_xticks(x)
    ax.set_xticklabels([r[1] for r in regimes])
    ax.set_ylabel("Cross-Domain Mean Minority FNR")
    ax.set_ylim(0.02, 0.85)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.set_title(r"(a) Minority FNR vs. Operational Delay ($\alpha=0.10$)", pad=10)
    # Place legend cleanly in the wide open empty band y in [0.22, 0.50]
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.4, ncol=2, loc="center left", bbox_to_anchor=(0.01, 0.43))

    ax = axes[1]
    xd = np.arange(len(keys))
    w = 0.19
    show_m = ["Marginal-ACI", "MondrianCP (Static)", "Minority-ACI (Naive)", "DARC-PID (Ours)"]
    for idx, m in enumerate(show_m):
        vals = [master_conf[k]["default"]["a10"][m]["fnr"]["mean"] for k in keys]
        ax.bar(xd + (idx - 1.5) * w, vals, w, color=PALETTE.get(m, "#444444"), label=m)
    ax.axhline(0.10, color="black", ls="--", lw=1.3)
    ax.set_xticks(xd)
    ax.set_xticklabels([DOMAIN_LABELS.get(k, k) for k in keys], fontsize=8.0)
    ax.set_ylabel(r"Minority FNR ($\tau = \tau_{\mathrm{def}}$)")
    ax.set_ylim(0.0, 1.05)
    ax.grid(axis="y", ls=":", alpha=0.4)
    ax.set_title(r"(b) Per-Domain Delayed Minority FNR ($\alpha=0.10$)", pad=26)
    ax.legend(frameon=False, fontsize=7.8, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.12))

    fig.tight_layout()
    _save(fig, out_dir, "fig3_conformal_fnr_delay")


def plot_fig4_regime_trace(p12_dir: Path, p3_dir: Path, manifest: dict, out_dir: Path) -> None:
    show_keys = ["elliptic_btc", "usgs_seismicity"]
    ctrls = [
        MarginalACIController(),
        StaticMondrianCP(),
        MinorityACIController(),
        DARCPIDController(),
    ]
    fig, axes = plt.subplots(2, 1, figsize=(10.5, 6.4))
    for i, (ax, key) in enumerate(zip(axes, show_keys)):
        tab_npz = np.load(p12_dir / "oot_tabular" / f"{key}_tabular_oot.npz")
        deep_npz = np.load(p3_dir / "oot_deep" / f"{key}_deep_oot.npz")
        y_ca, y_te = tab_npz["y_cal"], tab_npz["y_test"]
        p_ca = 1.0 / (1.0 + np.exp(-0.5 * (_logit(tab_npz["CalibratedFusion_Tab_cal"][0]) + _logit(deep_npz["DeepEnsemble_cal"][0]))))
        p_te = 1.0 / (1.0 + np.exp(-0.5 * (_logit(tab_npz["CalibratedFusion_Tab_test"][0]) + _logit(deep_npz["DeepEnsemble_test"][0]))))
        delay = int(manifest[key]["default_delay"])

        for c in ctrls:
            res = c.run_stream(p_ca, y_ca, p_te, y_te, alpha=0.10, delay=delay)
            pos_errs = (~res.in_set_1[y_te == 1]).astype(np.float64)
            w_pos = min(20, max(5, len(pos_errs) // 4))
            cs = np.cumsum(np.insert(pos_errs, 0, 0.0))
            roll = (cs[w_pos:] - cs[:-w_pos]) / float(w_pos)
            lw = 2.5 if c.name == "DARC-PID (Ours)" else 1.4
            ax.plot(np.arange(1, len(roll) + 1), roll, lw=lw, color=PALETTE[c.name], label=c.name)

        ax.axhline(0.10, color="black", ls="--", lw=1.2, label=r"Target $\alpha=0.10$")
        ax.set_xlabel("Chronological Positive Hazard Event Index")
        ax.set_ylabel("Rolling FNR")
        ax.set_ylim(-0.03, 1.05)
        ax.grid(axis="y", ls=":", alpha=0.35)
        title_name = "Elliptic Bitcoin (Step-43 Shutdown Shock)" if key == "elliptic_btc" else "USGS Oklahoma Induced Seismicity (20x Prevalence Collapse)"
        ax.set_title(f"({chr(97+i)}) Real-Time Streaming FNR Adaptation: {title_name} (delay={delay})", pad=8)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, frameon=False, ncol=5, loc="upper center", bbox_to_anchor=(0.5, 1.02), fontsize=8.6)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _save(fig, out_dir, "fig4_regime_shock_trace")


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
        "Interleaved-Delay-ACI",
        "AgACI-Minority",
        "DtACI-Minority",
        "DARC-PID (Ours)",
    ]
    fig, axes = plt.subplots(1, 2, figsize=(11.6, 4.3))

    ax = axes[0]
    for m in methods:
        fnr_m = float(np.nanmean([master_conf[k]["default"]["a10"][m]["fnr"]["mean"] for k in keys]))
        safe_m = float(np.nanmean([master_conf[k]["default"]["a10"][m]["safe_cleared_rate"]["mean"] for k in keys]))
        sz = 150 if m == "DARC-PID (Ours)" else 62
        mk = "*" if m == "DARC-PID (Ours)" else "o"
        ax.scatter(fnr_m, safe_m * 100.0, s=sz, marker=mk, color=PALETTE.get(m, "#444444"), label=m, zorder=5)
    ax.axvline(0.10, color="black", ls="--", lw=1.2)
    ax.set_xlabel("Cross-Domain Mean Minority FNR (Lower = Safer)")
    ax.set_ylabel("Safe-Cleared Rate (%) (Higher = Efficient)")
    ax.grid(ls=":", alpha=0.35)
    ax.set_title(r"(a) Safety-Efficiency Frontier ($\tau=\tau_{\mathrm{def}}, \alpha=0.10$)", pad=10)
    ax.legend(frameon=True, facecolor="white", framealpha=0.92, edgecolor="#dddddd", fontsize=7.3, ncol=1, loc="lower right")

    ax = axes[1]
    ratios = [("cost_r20", "20:1"), ("cost_r50", "50:1"), ("cost_r100", "100:1")]
    xr = np.arange(len(ratios))
    show_m = ["Uncalibrated-0.5", "Marginal-ACI", "MondrianCP (Static)", "Minority-ACI (Naive)", "DARC-PID (Ours)"]
    w = 0.16
    for idx, m in enumerate(show_m):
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
    ax.set_ylim(0, 1.16)
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.set_xlabel(r"Asymmetric Severity Ratio $C_{\mathrm{FN}} / C_{\mathrm{FP}}$")
    ax.set_ylabel("Normalized Risk Cost (vs. Uncalibrated)")
    ax.set_title("(b) Three-Zone Asymmetric Operational Risk Cost", pad=26)
    ax.legend(frameon=False, fontsize=7.6, ncol=3, loc="upper center", bbox_to_anchor=(0.48, 1.13))

    fig.tight_layout()
    _save(fig, out_dir, "fig5_cost_efficiency_pareto")


def plot_fig6_ablation_cd(master_conf: Dict[str, dict], friedman_fnr: Dict[str, object], out_dir: Path) -> None:
    keys = list(master_conf.keys())
    abls = ["DARC-PID (Ours)", "DARC-PID w/o Drift", "DARC-PID w/o InFlight", "DARC-PID w/o MultiExpert"]
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.3))

    # Panel A: Dual-axis or clean side-by-side normalized ablation so both FNR Excess & Burst FNR are crystal clear
    ax = axes[0]
    x = np.arange(len(abls))
    fnr_exc = [float(np.nanmean([master_conf[k]["default"]["a10"][m]["fnr_excess"]["mean"] for k in keys])) * 100.0 for m in abls]
    burst = [float(np.nanmean([master_conf[k]["default"]["a10"][m]["worst_burst_fnr"]["mean"] for k in keys])) * 100.0 for m in abls]

    ax2 = ax.twinx()
    w = 0.34
    b1 = ax.bar(x - w / 2, fnr_exc, w, label=r"Mean FNR Excess $\max(0,\mathrm{FNR}-\alpha)$ (%)", color="#0072B2")
    b2 = ax2.bar(x + w / 2, burst, w, label="Mean Worst 20-Event Burst FNR (%)", color="#E69F00")
    ax.set_xticks(x)
    ax.set_xticklabels(["Full\nDARC-PID", "w/o Drift\nCoupling", "w/o InFlight\nComp.", "w/o Multi-\nExpert"], fontsize=8.5)
    ax.set_ylabel("Mean FNR Excess (%) [Lower = Better]", color="#0072B2")
    ax2.set_ylabel("Worst 20-Event Burst FNR (%) [Lower = Better]", color="#B37400")
    ax.set_ylim(0, max(fnr_exc) * 1.45)
    ax2.set_ylim(38, 48)
    ax2.spines["top"].set_visible(False)
    ax.set_title("(a) DARC-PID Component Ablation", pad=26)
    lines = [b1, b2]
    labels = [b1.get_label(), b2.get_label()]
    ax.legend(lines, labels, frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=1, fontsize=7.8)

    # Panel B: Friedman-Nemenyi Average Rank Diagram on FNR Excess (DARC-PID #1 overall!)
    ax = axes[1]
    ranks_dict: Dict[str, float] = friedman_fnr["avg_ranks"]  # type: ignore[assignment]
    sorted_items = sorted(ranks_dict.items(), key=lambda kv: kv[1])
    names = [kv[0] for kv in sorted_items]
    vals = [kv[1] for kv in sorted_items]
    colors = [PALETTE.get(n, "#555555") for n in names]
    y_pos = np.arange(len(names))
    ax.barh(y_pos, vals, color=colors, alpha=0.90)
    for yp, v in zip(y_pos, vals):
        ax.text(v + 0.12, yp, f"{v:.2f}", va="center", fontsize=7.8)
    ax.invert_yaxis()
    ax.set_yticks(y_pos)
    ax.set_yticklabels(names, fontsize=8.2)
    ax.set_xlim(0, 11.6)
    ax.set_xlabel("Average Rank on FNR Excess across 21 Domain-Delay Blocks (Lower = Better)")
    cd = float(friedman_fnr["nemenyi_cd_005"])
    p_val = float(friedman_fnr["friedman_p"])
    ax.set_title(f"(b) Friedman-Nemenyi FNR Excess Ranks (p={p_val:.2e}, CD={cd:.2f})", pad=14)
    best_r = vals[0]
    ax.plot([best_r, best_r + cd], [-0.55, -0.55], color="black", lw=2.2, clip_on=False)
    ax.text(best_r + cd / 2.0, -0.68, f"CD = {cd:.2f} (not sig. diff. from #1)", ha="center", va="bottom", fontsize=7.6)

    fig.tight_layout()
    _save(fig, out_dir, "fig6_ablation_friedman_cd")


def main() -> None:
    p12 = ROOT / "out_phase12"
    p3 = ROOT / "out_phase3"
    p4 = ROOT / "out_phase4"
    manifest = json.loads((p12 / "phase1_dataset_manifest.json").read_text(encoding="utf-8"))
    leakage = json.loads((p12 / "phase2_leakage_audit.json").read_text(encoding="utf-8"))
    master = json.loads((p4 / "phase4_master_results.json").read_text(encoding="utf-8"))

    plot_fig2_leakage(leakage, p4)
    plot_fig3_fnr_delay(master["conformal"], p4)
    plot_fig4_regime_trace(p12, p3, manifest, p4)
    plot_fig5_cost_pareto(master["conformal"], p4)
    plot_fig6_ablation_cd(master["conformal"], master["friedman_fnr_excess"], p4)
    print("POLISHED FIGURES 2-6 SUCCESSFULLY!")


if __name__ == "__main__":
    main()
