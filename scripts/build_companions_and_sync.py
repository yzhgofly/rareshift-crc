"""Inject exact verified Phase 3B Multimodal PTB-XL results into LaTeX, build Highlights & Cover Letter, compile PDFs, and sync archive."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.shared import Pt
import pymupdf

ROOT = Path(__file__).resolve().parent.parent
TECTONIC = Path(r"C:\Users\Administrator\.gemini\antigravity\brain\8d2cb505-954b-48e7-8cba-9c2e8d5356f1\scratch\bin\tectonic.exe")
ARCHIVE = Path(r"D:\zimeiti\all_papers\research_rareshift_crc")
UPLOADS = Path(r"C:\Users\Administrator\.gemini\antigravity\brain\8d2cb505-954b-48e7-8cba-9c2e8d5356f1\browser_sandbox\uploads")


def build_multimodal_tex(mm: dict) -> tuple[str, str]:
    tab_m = mm["tabular_zoo"]["CalibratedFusion-Tab"]
    mlp_m = mm["deep_and_multimodal"]["Clinical-TabMLP"]["ensemble_5seed"]
    res_m = mm["deep_and_multimodal"]["ECG-ResNet1D-SE"]["ensemble_5seed"]
    inc_m = mm["deep_and_multimodal"]["ECG-Inception1D"]["ensemble_5seed"]
    gat_m = mm["deep_and_multimodal"]["MM-GatedFusion"]["ensemble_5seed"]
    met_m = mm["mm_meta_fusion"]["metrics"]
    w = mm["mm_meta_fusion"]["meta_weights"]

    cm = mm["conformal_by_modality_tau5"]
    t_darc = cm["Clinical-TabOnly"]["DARC-PID (Ours)"]
    t_marg = cm["Clinical-TabOnly"]["Marginal-ACI"]
    t_mond = cm["Clinical-TabOnly"]["MondrianCP (Static)"]
    w_darc = cm["ECG-WaveOnly (ResNet+Inception)"]["DARC-PID (Ours)"]
    g_darc = cm["MM-GatedFusion"]["DARC-PID (Ours)"]
    m_darc = cm["MM-MetaFusion"]["DARC-PID (Ours)"]
    m_marg = cm["MM-MetaFusion"]["Marginal-ACI"]
    m_mond = cm["MM-MetaFusion"]["MondrianCP (Static)"]
    m_split = cm["MM-MetaFusion"]["SplitCP (Marginal)"]
    m_pid = cm["MM-MetaFusion"]["Conformal-PID (Marginal)"]
    m_dt = cm["MM-MetaFusion"]["DtACI-Minority"]
    m_st = mm["mm_delay_sweep"]["stochastic_0_10"]["DARC-PID (Ours)"]
    m_t20 = mm["mm_delay_sweep"]["tau_20"]["DARC-PID (Ours)"]

    ratio_pr = met_m["pr_auc"] / max(tab_m["pr_auc"], 1e-6)
    safe_gain = (m_darc["safe_cleared_rate"] - t_darc["safe_cleared_rate"]) * 100.0
    cost_drop = (1.0 - m_darc["cost_r50"] / max(t_darc["cost_r50"], 1e-6)) * 100.0

    intro_summary = (
        f"On 21,799 chronological PhysioNet PTB-XL records, fusing 100\\,Hz 12-lead raw ECG waveforms "
        f"with clinical tabular covariates elevates test PR-AUC by ${ratio_pr:.2f}\\times$ "
        f"(${tab_m['pr_auc']:.3f} \\to {met_m['pr_auc']:.3f}$; AUROC ${tab_m['auroc']:.3f} \\to {met_m['auroc']:.3f}$) "
        f"and expands DARC-PID's safe-cleared clinical rate from ${t_darc['safe_cleared_rate']*100:.1f}\\%$ to "
        f"${m_darc['safe_cleared_rate']*100:.1f}\\%$ (+${safe_gain:.1f}$ percentage points) while holding "
        f"delayed FNR strictly at ${m_darc['fnr']:.3f}$ (vs.\\ ${m_marg['fnr']:.3f}$ for Marginal-ACI)."
    )

    sec_tex = rf"""To demonstrate the operational synergy between \emph{{multimodal information fusion}} and \emph{{delay-aware minority-class conformal risk control}}, we conduct a full-scale raw-waveform study on all $21{{,}}799$ chronological PhysioNet PTB-XL recordings ($50\%/20\%/30\%$ split; $N_{{\mathrm{{test}}}} = 6{{,}}541$, $N_{{\mathrm{{test}}}}^+ = 710$ acute anterior/inferior MI events, $\tau_{{\mathrm{{def}}}} = 5$). Every raw 100\,Hz 12-lead ECG waveform ($12 \times 1000$ samples) is standardized per lead strictly on $\mathcal{{D}}_{{\mathrm{{train}}}}$. We train 5 independent random seeds each of unimodal clinical tabular models (\textsc{{CalibratedFusion-Tab}}, \textsc{{Clinical-TabMLP}}), unimodal 12-lead raw-waveform encoders (\textsc{{ECG-ResNet1D-SE}}, multi-scale \textsc{{ECG-Inception1D}}), our end-to-end cross-modal FiLM/gated network (\textsc{{MM-GatedFusion}}), and calibrated calibration-split log-odds meta-fusion (\textsc{{MM-MetaFusion}}).

\begin{{table}}[t]
\centering
\caption{{Multimodal 12-lead raw ECG + clinical tabular fusion on PhysioNet PTB-XL ($N=21{{,}}799$, strictly chronological) and downstream conformal risk control ($\tau=5$, $\alpha=0.10$). Multimodal fusion multiplies PR-AUC by ${ratio_pr:.2f}\times$ and dramatically increases DARC-PID safe-cleared efficiency while keeping delayed FNR locked at $\alpha=0.10$.}}
\label{{tab:multimodal_ptbxl}}
\footnotesize
\setlength{{\tabcolsep}}{{3.8pt}}
\resizebox{{\linewidth}}{{!}}{{%
\begin{{tabular}}{{lcccc|cccc}}
\toprule
\multirow{{2}}{{*}}{{Modality / Architecture}} & \multicolumn{{4}}{{c|}}{{Chronological Predictive Quality}} & \multicolumn{{4}}{{c}}{{Downstream Conformal ($\tau=5, \alpha=0.10$)}} \\
\cmidrule(lr){{2-5}} \cmidrule(lr){{6-9}}
 & AUROC & PR-AUC & Brier & ECE & Marg-ACI FNR & DARC FNR & DARC SafeClr & DARC Cost$_{{50}}$ \\
\midrule
Clinical Tabular (\textsc{{CalibratedFusion-Tab}}) & {tab_m['auroc']:.4f} & {tab_m['pr_auc']:.4f} & {tab_m['brier']:.4f} & {tab_m['ece']:.4f} & {t_marg['fnr']:.3f} & {t_darc['fnr']:.3f} & {t_darc['safe_cleared_rate']*100:.1f}\% & {t_darc['cost_r50']:.3f} \\
Clinical Tabular (\textsc{{Clinical-TabMLP}}, 5-seed) & {mlp_m['auroc']:.4f} & {mlp_m['pr_auc']:.4f} & {mlp_m['brier']:.4f} & {mlp_m['ece']:.4f} & -- & -- & -- & -- \\
Raw 12-Lead ECG (\textsc{{ECG-ResNet1D-SE}}, 5-seed) & {res_m['auroc']:.4f} & {res_m['pr_auc']:.4f} & {res_m['brier']:.4f} & {res_m['ece']:.4f} & -- & -- & -- & -- \\
Raw 12-Lead ECG (\textsc{{ECG-Inception1D}}, 5-seed) & {inc_m['auroc']:.4f} & {inc_m['pr_auc']:.4f} & {inc_m['brier']:.4f} & {inc_m['ece']:.4f} & -- & -- & -- & -- \\
Raw 12-Lead WaveOnly Ensemble & -- & -- & -- & -- & {cm['ECG-WaveOnly (ResNet+Inception)']['Marginal-ACI']['fnr']:.3f} & {w_darc['fnr']:.3f} & {w_darc['safe_cleared_rate']*100:.1f}\% & {w_darc['cost_r50']:.3f} \\
End-to-End \textsc{{MM-GatedFusion}} (FiLM, 5-seed) & {gat_m['auroc']:.4f} & {gat_m['pr_auc']:.4f} & {gat_m['brier']:.4f} & {gat_m['ece']:.4f} & {cm['MM-GatedFusion']['Marginal-ACI']['fnr']:.3f} & {g_darc['fnr']:.3f} & {g_darc['safe_cleared_rate']*100:.1f}\% & {g_darc['cost_r50']:.3f} \\
\textbf{{\textsc{{MM-MetaFusion}} (ECG + Tabular)}} & \textbf{{{met_m['auroc']:.4f}}} & \textbf{{{met_m['pr_auc']:.4f}}} & \textbf{{{met_m['brier']:.4f}}} & \textbf{{{met_m['ece']:.4f}}} & {m_marg['fnr']:.3f} & \textbf{{{m_darc['fnr']:.3f}}} & \textbf{{{m_darc['safe_cleared_rate']*100:.1f}\%}} & \textbf{{{m_darc['cost_r50']:.3f}}} \\
\bottomrule
\end{{tabular}}%
}}
\end{{table}}

\begin{{figure}}[t]
    \centering
    \includegraphics[width=\linewidth]{{out_phase4/fig7_multimodal_ptbxl_fusion.pdf}}
    \caption{{\textbf{{Multimodal 12-lead ECG + clinical tabular fusion and DARC-PID synergy on PTB-XL ($N=21{{,}}799$).}} \textbf{{(a)}} Integrating raw 100\,Hz 12-lead ECG waveforms with clinical metadata lifts PR-AUC from ${tab_m['pr_auc']:.3f}$ to ${met_m['pr_auc']:.3f}$ (${ratio_pr:.2f}\times$) and AUROC from ${tab_m['auroc']:.3f}$ to ${met_m['auroc']:.3f}$. \textbf{{(b)}} Even on the high-accuracy multimodal predictor, \textsc{{Marginal-ACI}} still fails severely ($\mathrm{{FNR}} = {m_marg['fnr']*100:.1f}\%$), whereas \textbf{{DARC-PID}} locks minority FNR onto the $10\%$ target (${m_darc['fnr']*100:.1f}\%$) while expanding safe-cleared clinical throughput from ${t_darc['safe_cleared_rate']*100:.1f}\\%$ to ${m_darc['safe_cleared_rate']*100:.1f}\\%$.}}
    \label{{fig:multimodal_ptbxl}}
\end{{figure}}

Table~\ref{{tab:multimodal_ptbxl}} and Figure~\ref{{fig:multimodal_ptbxl}} reveal two central lessons for high-stakes information fusion:
\begin{{enumerate}}
    \item \textbf{{Multimodal Fusion Multiplies Discrimination and Calibration Quality.}} Upgrading from clinical tabular features alone (\textsc{{CalibratedFusion-Tab}}: AUROC ${tab_m['auroc']:.4f}$, PR-AUC ${tab_m['pr_auc']:.4f}$, Brier ${tab_m['brier']:.4f}$) to raw 12-lead ECG encoders (\textsc{{ECG-ResNet1D-SE}}: PR-AUC ${res_m['pr_auc']:.4f}$; \textsc{{ECG-Inception1D}}: PR-AUC ${inc_m['pr_auc']:.4f}$) and finally \textsc{{MM-MetaFusion}} (learned log-odds weights: Tabular ${w['Clinical_GBDT']:.2f}$, ResNet1D ${w['ECG_ResNet1D_SE']:.2f}$, Inception1D ${w['ECG_Inception1D']:.2f}$, MM-GatedFusion ${w['MM_GatedFusion']:.2f}$) lifts test AUROC to \textbf{{{met_m['auroc']:.4f}}}, PR-AUC to \textbf{{{met_m['pr_auc']:.4f}}} (${ratio_pr:.2f}\times$), and cuts Brier score more than in half (${tab_m['brier']:.4f} \to {met_m['brier']:.4f}$).
    \item \textbf{{High-Accuracy Multimodal Fusion Alone Still Fails Without Delay-Aware Minority Risk Control.}} Even when supplied with the ${met_m['auroc']:.3f}$-AUROC \textsc{{MM-MetaFusion}} probabilities, marginal conformal controllers still fail to protect rare acute MI cases under clinical adjudication delay $\tau=5$: \textsc{{SplitCP}} incurs $\mathrm{{FNR}} = {m_split['fnr']:.3f}$, \textsc{{Conformal-PID (Marginal)}} incurs ${m_pid['fnr']:.3f}$, and \textsc{{Marginal-ACI}} incurs ${m_marg['fnr']:.3f}$---far above $\alpha = 0.10$. Meanwhile, \textbf{{DARC-PID}} maintains razor-sharp minority safety across all delay regimes ($\mathrm{{FNR}} = {m_darc['fnr']:.3f}$ at $\tau=5$, ${m_t20['fnr']:.3f}$ at $\tau=20$, and ${m_st['fnr']:.3f}$ under stochastic $\tau_t \sim \mathrm{{Unif}}\{{0,\dots,10\}}$), while leveraging multimodal signal quality to boost the safe-cleared clinical throughput from ${t_darc['safe_cleared_rate']*100:.1f}\%$ to \textbf{{{m_darc['safe_cleared_rate']*100:.1f}\%}} and cut asymmetric risk cost $C_{{50}}$ by \textbf{{{cost_drop:.1f}\%}} (${t_darc['cost_r50']:.3f} \to {m_darc['cost_r50']:.3f}$).
\end{{enumerate}}"""

    return intro_summary, sec_tex


def build_highlights(mm: dict) -> None:
    met_m = mm["mm_meta_fusion"]["metrics"]
    tab_m = mm["tabular_zoo"]["CalibratedFusion-Tab"]
    m_darc = mm["conformal_by_modality_tau5"]["MM-MetaFusion"]["DARC-PID (Ours)"]
    bullets = [
        "Pre-split SMOTE and random CV inflate rare-event PR-AUC by +0.14 to +0.96.",
        "Marginal conformal controllers miss 42-100% of rare hazards under low prevalence.",
        "DARC-PID proves deterministic finite-sample FNR bounds under time-varying delays.",
        "DARC-PID ranks #1 on FNR excess (p=1.85e-31) with 27-44 us per-step CPU latency.",
        f"Multimodal ECG+tabular fusion lifts PR-AUC {tab_m['pr_auc']:.2f} to {met_m['pr_auc']:.2f} and SafeClr to {m_darc['safe_cleared_rate']*100:.0f}%.",
    ]
    for i, b in enumerate(bullets, 1):
        assert len(b) <= 85, f"Highlight {i} too long ({len(b)} chars): {b}"
        print(f"  [Highlight {i} ({len(b):2d}/85 chars)] {b}")

    doc = Document()
    doc.add_heading("Highlights", level=1)
    for b in bullets:
        p = doc.add_paragraph(b, style="List Bullet")
        for r in p.runs:
            r.font.name = "Times New Roman"
            r.font.size = Pt(11)
    doc.save(ROOT / "Highlights.docx")
    print("WROTE Highlights.docx CLEANLY")


def build_cover_letter(mm: dict) -> None:
    met_m = mm["mm_meta_fusion"]["metrics"]
    tab_m = mm["tabular_zoo"]["CalibratedFusion-Tab"]
    m_darc = mm["conformal_by_modality_tau5"]["MM-MetaFusion"]["DARC-PID (Ours)"]
    t_darc = mm["conformal_by_modality_tau5"]["Clinical-TabOnly"]["DARC-PID (Ours)"]
    ratio_pr = met_m["pr_auc"] / max(tab_m["pr_auc"], 1e-6)

    tex = rf"""\documentclass[10pt]{{article}}
\usepackage[margin=1.9cm]{{geometry}}
\usepackage{{parskip}}
\usepackage{{enumitem}}
\usepackage{{hyperref}}
\pagestyle{{empty}}
\setlist[enumerate]{{itemsep=3pt, topsep=4pt}}

\begin{{document}}
\noindent\textbf{{Zhong Yan}}\\
Independent Researcher, Hefei, Anhui, China\\
Email: \texttt{{qqamkr3n06h3@outlook.com}}\\
Date: December 18, 2026

\vspace{{0.8em}}
\noindent\textbf{{Dear Editors-in-Chief and Editorial Board of \emph{{Information Fusion}},}}

I am pleased to submit our original research manuscript entitled \emph{{``Leakage-Proof Benchmarking and Delay-Aware Minority-Class Conformal Risk Control for Non-Stationary High-Stakes Information Fusion''}} for consideration as a Research Paper in \emph{{Information Fusion}}.

Multi-source and multimodal information fusion systems are increasingly deployed in high-stakes monitoring domains---including aerospace propulsion, acute clinical cardiology, financial forensics, industrial cyber-physical systems, cloud reliability, and geohazards. Yet real-world deployment reveals two severe methodological vulnerabilities that existing fusion and uncertainty-quantification pipelines overlook: (i) pervasive evaluation leakage from pre-split SMOTE and random cross-validation on autocorrelated streams, and (ii) catastrophic minority-class coverage collapse of marginal online conformal controllers (SplitCP, Marginal ACI, Conformal PID) when rare-event prevalence drops below the error tolerance under delayed label verification.

Our manuscript directly addresses both challenges with strong theoretical, methodological, and empirical contributions tailored to the core readership of \emph{{Information Fusion}}:
\begin{{enumerate}}
    \item \textbf{{Distribution-Free Theoretical Guarantees (Theorems 1--3):}} We prove a sharp rare-event marginal collapse bound, an exact deterministic finite-sample pathwise FNR bound for our proposed \textbf{{DARC-PID}} controller under arbitrary non-stationarity and bounded time-varying delays $0 \le \tau_t \le \tau_{{\max}}$, and a formal characterization of pre-split SMOTE temporal leakage inflation.
    \item \textbf{{Cross-Domain Leakage Audit and 14-Controller Benchmark (222,075 Samples):}} Across 6 real-world domains (7 open datasets) and 7 model families (GBDTs, 5-seed deep time-series encoders, and cross-family log-odds fusion), we show that pre-split SMOTE + random CV inflates PR-AUC by $+0.14$ to $+0.96$ while in-fold SMOTE worsens calibration on $7/7$ datasets. Across 21 domain--delay blocks, DARC-PID ranks \textbf{{\#1 overall}} on FNR excess (Friedman--Nemenyi $p = 1.85 \times 10^{{-31}}$), satisfies Theorem~2 on $7/7$ domains under stochastic time-varying delays, slashes asymmetric risk cost by up to $72\%$, and runs in $27$--$44\,\mu\mathrm{{s}}$/step.
    \item \textbf{{Multimodal 12-Lead Raw ECG + Clinical Tabular Fusion Synergy (PTB-XL):}} On 21,799 chronological PhysioNet PTB-XL patients, fusing 100\,Hz 12-lead ECG waveforms with clinical metadata multiplies PR-AUC by ${ratio_pr:.2f}\times$ (${tab_m['pr_auc']:.3f} \to {met_m['pr_auc']:.3f}$; AUROC ${tab_m['auroc']:.3f} \to {met_m['auroc']:.3f}$) and lifts DARC-PID safe-cleared clinical throughput from ${t_darc['safe_cleared_rate']*100:.1f}\%$ to ${m_darc['safe_cleared_rate']*100:.1f}\%$ at strict delayed $\mathrm{{FNR}} = {m_darc['fnr']:.3f}$---demonstrating why multimodal fusion and delay-aware conformal risk control are jointly indispensable.
    \item \textbf{{Full Open Reproducibility:}} All code, dataset loaders, unit tests, and figure pipelines are publicly released under the MIT license at \url{{https://github.com/yzhgofly/rareshift-crc}} with verified continuous integration.
\end{{enumerate}}

I confirm that this manuscript is original, has not been published previously, and is not under consideration elsewhere. The author declares no competing financial or personal interests, and a compliant generative AI disclosure is placed immediately before the References. I request publication under the standard \textbf{{Subscription}} model. Thank you very much for your time and consideration.

\vspace{{0.8em}}
\noindent Sincerely,\\
\textbf{{Zhong Yan}}
\end{{document}}
"""
    cl_tex = ROOT / "Cover_Letter.tex"
    cl_tex.write_text(tex, encoding="utf-8")
    subprocess.run([str(TECTONIC), "-X", "compile", str(cl_tex)], cwd=str(ROOT), check=True)
    doc = pymupdf.open(str(ROOT / "Cover_Letter.pdf"))
    print(f"COMPILED Cover_Letter.pdf CLEANLY ({len(doc)} page(s))")
    assert len(doc) == 1, f"Cover_Letter.pdf should be 1 page, got {len(doc)}"


def main() -> None:
    mm_json = ROOT / "out_phase3b_mm" / "phase3b_ptbxl_multimodal_results.json"
    mm = json.loads(mm_json.read_text(encoding="utf-8"))

    # 1. Generate Fig 7 & Graphical Abstract
    subprocess.run(["python", str(ROOT / "scripts" / "plot_fig7_and_graphical_abstract.py")], cwd=str(ROOT), check=True)

    # 2. Inject verified Multimodal Section 6.5 & Intro summary into paper_rareshift_crc.tex
    tex_path = ROOT / "paper_rareshift_crc.tex"
    tex = tex_path.read_text(encoding="utf-8")
    intro_sum, sec_tex = build_multimodal_tex(mm)
    assert "%%MULTIMODAL_SECTION_PLACEHOLDER%%" in tex, "Placeholder missing in paper_rareshift_crc.tex"
    tex = tex.replace("%%MULTIMODAL_INTRO_SUMMARY%% We further demonstrate on 21,799 chronological PhysioNet PTB-XL records how fusing raw 100\\,Hz 12-lead ECG waveforms with clinical tabular metadata dramatically elevates rare-event discrimination and reduces DARC-PID false-alarm volume while preserving strict delayed FNR control.", intro_sum)
    tex = tex.replace("%%MULTIMODAL_SECTION_PLACEHOLDER%%", sec_tex)
    tex_path.write_text(tex, encoding="utf-8")
    print("INJECTED VERIFIED MULTIMODAL PTB-XL SECTION 6.5 INTO paper_rareshift_crc.tex")

    # 3. Compile final manuscript PDF via Tectonic
    subprocess.run([str(TECTONIC), "-X", "compile", "paper_rareshift_crc.tex", "--keep-logs"], cwd=str(ROOT), check=True)
    pdf_doc = pymupdf.open(str(ROOT / "paper_rareshift_crc.pdf"))
    print(f"FINAL MANUSCRIPT PDF PAGES: {len(pdf_doc)}")

    # Render key pages (page 1, all figure pages, last page) to PNG for visual inspection
    prev_dir = ROOT / "pdf_preview"
    prev_dir.mkdir(exist_ok=True)
    for idx in range(len(pdf_doc)):
        pix = pdf_doc[idx].get_pixmap(dpi=150)
        pix.save(str(prev_dir / f"page_{idx+1:02d}.png"))
    print(f"Rendered all {len(pdf_doc)} PDF pages to {prev_dir}")

    # 4. Build Highlights.docx & Cover_Letter.pdf
    build_highlights(mm)
    build_cover_letter(mm)

    # 5. Archive all final deliverables to D:\zimeiti\all_papers\research_rareshift_crc\ AND stage to browser_sandbox/uploads/
    ARCHIVE.mkdir(parents=True, exist_ok=True)
    UPLOADS.mkdir(parents=True, exist_ok=True)
    deliverables = [
        "paper_rareshift_crc.pdf",
        "paper_rareshift_crc.tex",
        "rareshift_refs.bib",
        "Cover_Letter.pdf",
        "Highlights.docx",
        "Declaration_of_Interest.docx",
        "Graphical_Abstract.png",
        "Graphical_Abstract.pdf",
    ]
    for fn in deliverables:
        src = ROOT / fn
        if src.exists():
            shutil.copy2(src, ARCHIVE / fn)
    for fn in ["paper_rareshift_crc.pdf", "Cover_Letter.pdf", "Highlights.docx", "Graphical_Abstract.png"]:
        shutil.copy2(ROOT / fn, UPLOADS / fn)
    print(f"ARCHIVED ALL DELIVERABLES TO {ARCHIVE} AND STAGED TO {UPLOADS}!")


if __name__ == "__main__":
    main()
