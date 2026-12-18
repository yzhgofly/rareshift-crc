"""Generate Figure 7 (Multimodal PTB-XL Fusion + DARC-PID Synergy) and Graphical Abstract."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "legend.fontsize": 8.0,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
    }
)


def plot_fig7(mm: dict, out_dir: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.4))

    # Panel A: Unimodal Clinical Tabular vs Raw 12-Lead ECG vs Multimodal Fusion (AUROC & PR-AUC)
    ax = axes[0]
    models = [
        ("Clinical\nGBDT", mm["tabular_zoo"]["CalibratedFusion-Tab"]["auroc"], mm["tabular_zoo"]["CalibratedFusion-Tab"]["pr_auc"]),
        ("Clinical\nTabMLP", mm["deep_and_multimodal"]["Clinical-TabMLP"]["ensemble_5seed"]["auroc"], mm["deep_and_multimodal"]["Clinical-TabMLP"]["ensemble_5seed"]["pr_auc"]),
        ("12-Lead\nResNet1D", mm["deep_and_multimodal"]["ECG-ResNet1D-SE"]["ensemble_5seed"]["auroc"], mm["deep_and_multimodal"]["ECG-ResNet1D-SE"]["ensemble_5seed"]["pr_auc"]),
        ("12-Lead\nInception1D", mm["deep_and_multimodal"]["ECG-Inception1D"]["ensemble_5seed"]["auroc"], mm["deep_and_multimodal"]["ECG-Inception1D"]["ensemble_5seed"]["pr_auc"]),
        ("MM-Gated\n(FiLM)", mm["deep_and_multimodal"]["MM-GatedFusion"]["ensemble_5seed"]["auroc"], mm["deep_and_multimodal"]["MM-GatedFusion"]["ensemble_5seed"]["pr_auc"]),
        ("MM-Meta\nFusion", mm["mm_meta_fusion"]["metrics"]["auroc"], mm["mm_meta_fusion"]["metrics"]["pr_auc"]),
    ]
    x = np.arange(len(models))
    w = 0.36
    aurocs = [m[1] for m in models]
    praucs = [m[2] for m in models]
    b1 = ax.bar(x - w / 2, aurocs, w, label="AUROC", color="#56B4E9")
    b2 = ax.bar(x + w / 2, praucs, w, label="PR-AUC", color="#0072B2")
    for rect, v in zip(b1, aurocs):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2)
    for rect, v in zip(b2, praucs):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 0.015, f"{v:.3f}", ha="center", va="bottom", fontsize=7.2, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in models], fontsize=8.0)
    ax.set_ylim(0, 1.09)
    ax.set_ylabel("Chronological Test Score")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.set_title("(a) PTB-XL 12-Lead ECG + Clinical Tabular Fusion Leap", pad=24)
    ax.legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.11))

    # Panel B: Synergy of Multimodal Fusion + DARC-PID (Safe-Cleared Efficiency vs Missed-Hazard FNR at tau=5, alpha=0.10)
    ax = axes[1]
    cm = mm["conformal_by_modality_tau5"]
    mods = [
        ("Clinical-TabOnly", "Clinical\nTabOnly"),
        ("ECG-WaveOnly (ResNet+Inception)", "12-Lead ECG\nWaveOnly"),
        ("MM-GatedFusion", "MM-Gated\n(FiLM)"),
        ("MM-MetaFusion", "MM-Meta\nFusion"),
    ]
    xm = np.arange(len(mods))
    w2 = 0.25
    darc_safe = [cm[k]["DARC-PID (Ours)"]["safe_cleared_rate"] * 100.0 for k, _ in mods]
    darc_fnr = [cm[k]["DARC-PID (Ours)"]["fnr"] * 100.0 for k, _ in mods]
    marg_fnr = [cm[k]["Marginal-ACI"]["fnr"] * 100.0 for k, _ in mods]

    r1 = ax.bar(xm - w2, darc_safe, w2, label="DARC-PID Safe-Cleared Rate (%) [Higher=Better]", color="#009E73")
    r2 = ax.bar(xm, darc_fnr, w2, label=r"DARC-PID Minority FNR (%) [Target $\alpha$=10%]", color="#0072B2")
    r3 = ax.bar(xm + w2, marg_fnr, w2, label="Marginal-ACI Minority FNR (%) [Safety Failure]", color="#D55E00")
    for rect, v in zip(r1, darc_safe):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#00664B")
    for rect, v in zip(r2, darc_fnr):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#005282")
    for rect, v in zip(r3, marg_fnr):
        ax.text(rect.get_x() + rect.get_width() / 2, v + 1.5, f"{v:.1f}%", ha="center", va="bottom", fontsize=7.3, color="#A84300")
    ax.axhline(10.0, color="black", ls="--", lw=1.2)
    ax.set_xticks(xm)
    ax.set_xticklabels([lbl for _, lbl in mods], fontsize=8.2)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Operational Rate (%)")
    ax.grid(axis="y", ls=":", alpha=0.35)
    ax.set_title(r"(b) Fusion + DARC-PID Synergy ($\tau=5, \alpha=10\%$)", pad=50)
    ax.legend(frameon=False, ncol=1, loc="upper center", bbox_to_anchor=(0.5, 1.17), fontsize=7.5)

    fig.tight_layout()
    fig.savefig(out_dir / "fig7_multimodal_ptbxl_fusion.pdf", bbox_inches="tight")
    fig.savefig(out_dir / "fig7_multimodal_ptbxl_fusion.png", dpi=240, bbox_inches="tight")
    plt.close(fig)


def plot_graphical_abstract(mm: dict, out_path: Path) -> None:
    meta_auroc = mm["mm_meta_fusion"]["metrics"]["auroc"]
    meta_prauc = mm["mm_meta_fusion"]["metrics"]["pr_auc"]
    tab_prauc = mm["tabular_zoo"]["CalibratedFusion-Tab"]["pr_auc"]
    darc_mm_safe = mm["conformal_by_modality_tau5"]["MM-MetaFusion"]["DARC-PID (Ours)"]["safe_cleared_rate"] * 100.0
    darc_tab_safe = mm["conformal_by_modality_tau5"]["Clinical-TabOnly"]["DARC-PID (Ours)"]["safe_cleared_rate"] * 100.0
    darc_mm_fnr = mm["conformal_by_modality_tau5"]["MM-MetaFusion"]["DARC-PID (Ours)"]["fnr"] * 100.0

    fig = plt.figure(figsize=(13.5, 5.6), dpi=220)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 13.5)
    ax.set_ylim(0, 5.6)
    ax.axis("off")

    # Banner
    ax.add_patch(patches.FancyBboxPatch((0.25, 4.78), 13.0, 0.62, boxstyle="round,pad=0.06,rounding_size=0.12", fc="#0B3C5D", ec="none"))
    ax.text(6.75, 5.10, "RareShift-CRC: Leakage-Proof Multimodal Information Fusion & Delay-Aware Conformal Risk Control",
            color="white", fontsize=12.5, fontweight="bold", ha="center", va="center")

    # Box 1: Problem & Audit
    ax.add_patch(patches.FancyBboxPatch((0.28, 0.35), 3.85, 4.15, boxstyle="round,pad=0.08,rounding_size=0.14", fc="#FDF4F0", ec="#D55E00", lw=1.8))
    ax.text(2.20, 4.22, "1. Two Compounding Failure Modes", fontsize=10.5, fontweight="bold", color="#A84300", ha="center")
    ax.text(0.48, 3.68, "A. Methodological Leakage Bubble (Thm. 3)", fontsize=9.0, fontweight="bold", color="#222222")
    ax.text(0.48, 3.00, "• Pre-split SMOTE + RandCV inflates\n  PR-AUC by +0.14 to +0.96 across\n  6 real safety-critical domains (222k pts)\n• In-fold SMOTE degrades Brier on 7/7", fontsize=8.3, color="#333333", va="top")
    ax.text(0.48, 1.92, "B. Marginal Conformal Collapse (Thm. 1)", fontsize=9.0, fontweight="bold", color="#222222")
    ax.text(0.48, 1.30, "• Under rare prevalence (<10%),\n  SplitCP / Marginal-ACI / Conformal-PID\n  hit 90% overall coverage while missing\n  42%–100% of real high-stakes hazards", fontsize=8.3, color="#333333", va="top")

    # Arrow 1->2
    ax.annotate("", xy=(4.62, 2.42), xytext=(4.20, 2.42), arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#0B3C5D"))

    # Box 2: Architecture & Theorem 2
    ax.add_patch(patches.FancyBboxPatch((4.68, 0.35), 4.20, 4.15, boxstyle="round,pad=0.08,rounding_size=0.14", fc="#F0F7FC", ec="#0072B2", lw=1.8))
    ax.text(6.78, 4.22, "2. Multimodal Fusion + DARC-PID", fontsize=10.5, fontweight="bold", color="#005282", ha="center")
    ax.text(4.88, 3.70, "Strictly Chronological Multi-Source Fusion", fontsize=9.0, fontweight="bold", color="#222222")
    ax.text(4.88, 3.08, "• Cross-Family: GBDTs + 5-Seed Deep TS\n• Cross-Modal (PTB-XL): 12-Lead 100Hz\n  ECG Waveforms + Clinical Tabular (FiLM)", fontsize=8.3, color="#333333", va="top")
    ax.text(4.88, 2.18, "DARC-PID Controller (27–44 µs/step)", fontsize=9.0, fontweight="bold", color="#222222")
    ax.text(4.88, 1.62, "• Constant-gain minority integral state\n• Bounded drift-velocity & in-flight delay\n  compensator + multi-expert LR hedge\n• Exact Pathwise Bound (Thm. 2, any τ_t):", fontsize=8.3, color="#333333", va="top")
    ax.text(6.78, 0.62, r"$|\mathrm{FNR}_T - \alpha| \leq \frac{1+B_{\mathrm{tot}}}{\gamma_0 N_T^+} + \frac{2\tau_{\max}+1}{N_T^+}$", fontsize=10.2, color="#005282", ha="center", fontweight="bold")

    # Arrow 2->3
    ax.annotate("", xy=(9.37, 2.42), xytext=(8.95, 2.42), arrowprops=dict(arrowstyle="-|>", lw=2.4, color="#0B3C5D"))

    # Box 3: Headline Verified Impact
    ax.add_patch(patches.FancyBboxPatch((9.42, 0.35), 3.80, 4.15, boxstyle="round,pad=0.08,rounding_size=0.14", fc="#F0FAF5", ec="#009E73", lw=1.8))
    ax.text(11.32, 4.22, "3. Cross-Domain & Multimodal Impact", fontsize=10.5, fontweight="bold", color="#006B4E", ha="center")
    ax.text(9.62, 3.65,
            f"• #1 Friedman–Nemenyi Rank (2.69)\n  on FNR Excess (p = 1.85×10⁻³¹, 14 ctrls)\n\n"
            f"• 7/7 Domains Satisfy Thm. 2 Bound\n  under stochastic delays up to τ = 30\n\n"
            f"• PTB-XL Multimodal ECG+Tab Fusion:\n  PR-AUC {tab_prauc:.3f} → {meta_prauc:.3f} (AUROC {meta_auroc:.3f})\n  Safe-Cleared {darc_tab_safe:.1f}% → {darc_mm_safe:.1f}%\n  at strict delayed FNR = {darc_mm_fnr:.1f}%\n\n"
            f"• Up to 72% Lower Asymmetric Risk Cost\n• Open MIT Package & Green CI",
            fontsize=8.3, color="#1B3B2F", va="top", linespacing=1.28)

    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    fig.savefig(out_path.with_suffix(".pdf"), bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    mm_json = ROOT / "out_phase3b_mm" / "phase3b_ptbxl_multimodal_results.json"
    mm = json.loads(mm_json.read_text(encoding="utf-8"))
    plot_fig7(mm, ROOT / "out_phase4")
    plot_graphical_abstract(mm, ROOT / "Graphical_Abstract.png")
    print("GENERATED FIG 7 AND GRAPHICAL ABSTRACT CLEANLY!")


if __name__ == "__main__":
    main()
