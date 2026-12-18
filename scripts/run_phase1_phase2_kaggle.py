"""Phase 1 & Phase 2 Cloud Runner (Kaggle Free CPU/GPU — 0 Colab Compute Units).

Executes:
  1. Automated download & schema/drift verification of all 6 real-world benchmark domains (+ secondary subsets).
  2. High-resolution numerical verification of Theorems 1, 2, and 3.
  3. 4-Axis Leakage Audit across every verified real-world dataset.
  4. 5-seed Tabular Model Zoo (LightGBM, XGBoost, CatBoost, CalibratedFusion-Tab) strictly on past train splits,
     saving all out-of-time (cal_probs, test_probs, labels) arrays to `out_phase12/oot_tabular/` for downstream fusion.
  5. Complete Conformal Controller Benchmark (9 SOTA methods + 3 DARC-PID ablations) across multiple alpha & delay levels.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Ensure repo root is importable
ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rareshift.controllers import build_all_controllers
from rareshift.datasets import load_benchmark_dataset
from rareshift.leakage import make_chronological_split, run_leakage_audit
from rareshift.metrics import evaluate_conformal_stream, evaluate_probabilistic_predictions
from rareshift.models_tabular import train_and_predict_tabular_zoo
from rareshift.theory import (
    verify_theorem1_marginal_collapse,
    verify_theorem2_delayed_fnr_bound,
    verify_theorem3_smote_leakage_inflation,
)

DATASET_KEYS = [
    "cmapss_fd002",
    "ptbxl_ecg",
    "elliptic_btc",
    "skab_cps",
    "psm_cloud",
    "usgs_seismicity",
    "uci_seismic_bumps",
]
SEEDS = [42, 101, 202, 303, 404]
ALPHAS = [0.05, 0.10, 0.15, 0.20]


def main() -> None:
    t0 = time.time()
    out_dir = Path(os.environ.get("RARESHIFT_OUT", "./out_phase12"))
    cache_dir = Path(os.environ.get("RARESHIFT_CACHE", "./data_cache"))
    oot_dir = out_dir / "oot_tabular"
    out_dir.mkdir(parents=True, exist_ok=True)
    oot_dir.mkdir(parents=True, exist_ok=True)

    print("=== [1/4] Verifying Theorems 1, 2, and 3 numerically ===", flush=True)
    theory_res = {
        "theorem1_marginal_collapse": verify_theorem1_marginal_collapse(
            prevalences=(0.005, 0.01, 0.02, 0.05, 0.08, 0.15), alpha=0.10, T=6000, seed=42
        ),
        "theorem2_delayed_fnr_bound": verify_theorem2_delayed_fnr_bound(
            delays=(0, 1, 5, 10, 15, 30, 50), alpha=0.10, gamma0=0.05, T=8000, prevalence=0.05, seed=123
        ),
        "theorem3_smote_leakage_inflation": verify_theorem3_smote_leakage_inflation(
            rhos=(0.0, 0.4, 0.7, 0.85, 0.95), n_steps=1600, n_features=10, prevalence=0.05, seed=7
        ),
    }
    (out_dir / "phase1_theory_verification.json").write_text(json.dumps(theory_res, indent=2), encoding="utf-8")
    all_t2_ok = all(r["bound_satisfied"] for r in theory_res["theorem2_delayed_fnr_bound"])
    print(f"  Theorem 2 exact pathwise bound satisfied across all delays: {all_t2_ok}", flush=True)

    print("\n=== [2/4] Downloading & Auditing 6+ Real-World Open Datasets ===", flush=True)
    manifest: Dict[str, object] = {}
    bundles = {}
    for key in DATASET_KEYS:
        ts = time.time()
        try:
            b = load_benchmark_dataset(key, cache_dir=cache_dir)
            sp = make_chronological_split(len(b.y), train_frac=0.50, cal_frac=0.20)
            p_tr = float(np.mean(b.y[sp.train_idx]))
            p_ca = float(np.mean(b.y[sp.cal_idx]))
            p_te = float(np.mean(b.y[sp.test_idx]))
            info = {
                "status": "OK",
                "domain": b.domain,
                "n_samples": int(len(b.y)),
                "n_features": int(b.X_tab.shape[1]),
                "seq_len": int(b.seq_len),
                "default_delay": int(b.default_delay),
                "n_pos_total": int(np.sum(b.y == 1)),
                "prevalence_total": float(np.mean(b.y)),
                "n_train": int(len(sp.train_idx)),
                "n_cal": int(len(sp.cal_idx)),
                "n_test": int(len(sp.test_idx)),
                "prevalence_train": p_tr,
                "prevalence_cal": p_ca,
                "prevalence_test": p_te,
                "n_pos_test": int(np.sum(b.y[sp.test_idx] == 1)),
                "load_sec": round(time.time() - ts, 2),
                "meta": b.meta,
            }
            manifest[key] = info
            bundles[key] = (b, sp)
            print(
                f"  [OK] {key:18s} | {b.domain:30s} | N={len(b.y):6d} D={b.X_tab.shape[1]:3d} | "
                f"prev tr/ca/te={p_tr:.3f}/{p_ca:.3f}/{p_te:.3f} (N_pos_te={info['n_pos_test']}) | {info['load_sec']}s",
                flush=True,
            )
        except Exception as exc:
            manifest[key] = {"status": "FAILED", "error": f"{type(exc).__name__}: {exc}", "trace": traceback.format_exc()[-600:]}
            print(f"  [FAIL] {key}: {exc}", flush=True)

    (out_dir / "phase1_dataset_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print("\n=== [3/4] Running 4-Axis Leakage Audit across All Verified Real Datasets ===", flush=True)
    leakage_results: Dict[str, object] = {}
    for key, (b, _sp) in bundles.items():
        t_l = time.time()
        try:
            # Cap very large datasets for fast RF/GBDT leakage audit only if >25k (preserving chronological span via tail 25k)
            X_l, y_l = b.X_tab, b.y
            if len(y_l) > 25000:
                X_l = X_l[-25000:]
                y_l = y_l[-25000:]
            audit = run_leakage_audit(
                X_l,
                y_l,
                model_factory=lambda s: RandomForestClassifier(
                    n_estimators=100, max_depth=12, class_weight="balanced_subsample", random_state=s, n_jobs=-1
                ),
                seed=42,
            )
            leakage_results[key] = audit
            inf = audit["inflation_summary"]
            print(
                f"  [LEAK] {key:18s} | Clean PR-AUC={audit['clean_temporal_cost_sensitive']['pr_auc']:.3f} | "
                f"PreSplit-SMOTE PR-AUC={audit['leaky_presplit_smote_random_cv']['pr_auc']:.3f} "
                f"(+{inf['presplit_smote_prauc_delta']:.3f}) | RandCV={audit['leaky_random_cv_no_smote']['pr_auc']:.3f} | {time.time()-t_l:.1f}s",
                flush=True,
            )
        except Exception as exc:
            leakage_results[key] = {"error": str(exc)}
            print(f"  [LEAK-ERR] {key}: {exc}", flush=True)

    (out_dir / "phase2_leakage_audit.json").write_text(json.dumps(leakage_results, indent=2), encoding="utf-8")

    print("\n=== [4/4] Training 5-Seed Tabular Zoo + Full 12-Controller Conformal Evaluation ===", flush=True)
    tabular_summary: Dict[str, object] = {}
    controllers = build_all_controllers(include_ablations=True)

    for key, (b, sp) in bundles.items():
        t_d = time.time()
        X_tr, y_tr = b.X_tab[sp.train_idx], b.y[sp.train_idx]
        X_ca, y_ca = b.X_tab[sp.cal_idx], b.y[sp.cal_idx]
        X_te, y_te = b.X_tab[sp.test_idx], b.y[sp.test_idx]

        ds_entry: Dict[str, object] = {
            "domain": b.domain,
            "default_delay": int(b.default_delay),
            "models": {},
            "conformal": {},
        }
        model_seed_metrics: Dict[str, List[Dict[str, float]]] = {}
        # Store seed-averaged probabilities for clean conformal summary + per-seed arrays for uncertainty bands
        seed_preds_store: Dict[str, Dict[str, np.ndarray]] = {}

        for seed in SEEDS:
            preds = train_and_predict_tabular_zoo(X_tr, y_tr, X_ca, y_ca, X_te, seed=seed)
            for m_name, (p_ca, p_te) in preds.items():
                met = evaluate_probabilistic_predictions(y_te, p_te)
                model_seed_metrics.setdefault(m_name, []).append(met)
                seed_preds_store.setdefault(m_name, {"cal": [], "test": []})
                seed_preds_store[m_name]["cal"].append(p_ca)
                seed_preds_store[m_name]["test"].append(p_te)

        # Save out-of-time predictions to disk for Phase 3/4 cross-family Tabular+Deep fusion
        save_dict = {"y_cal": y_ca, "y_test": y_te}
        for m_name, d_arr in seed_preds_store.items():
            cal_stack = np.stack(d_arr["cal"], axis=0).astype(np.float32)   # (n_seeds, n_cal)
            test_stack = np.stack(d_arr["test"], axis=0).astype(np.float32) # (n_seeds, n_test)
            safe_m = m_name.replace("-", "_").replace(" ", "_")
            save_dict[f"{safe_m}_cal"] = cal_stack
            save_dict[f"{safe_m}_test"] = test_stack
            # Aggregate mean/std across 5 seeds
            mets = model_seed_metrics[m_name]
            ds_entry["models"][m_name] = {
                k_m: {
                    "mean": float(np.nanmean([x[k_m] for x in mets])),
                    "std": float(np.nanstd([x[k_m] for x in mets])),
                }
                for k_m in ("auroc", "pr_auc", "brier", "ece")
            }
        np.savez_compressed(oot_dir / f"{key}_tabular_oot.npz", **save_dict)

        # Evaluate all 12 conformal controllers on primary fusion model across seeds, alphas, and delays
        primary_model = "CalibratedFusion-Tab" if "CalibratedFusion-Tab" in seed_preds_store else list(seed_preds_store.keys())[0]
        delays_to_test = sorted(list({0, int(b.default_delay), int(b.default_delay * 2)}))
        conf_table: Dict[str, object] = {}

        for tau in delays_to_test:
            for alpha in ALPHAS:
                setting_key = f"tau{tau}_a{int(round(alpha * 100)):02d}"
                conf_table[setting_key] = {}
                for ctrl in controllers:
                    seed_runs = []
                    for s_idx in range(len(SEEDS)):
                        p_ca = seed_preds_store[primary_model]["cal"][s_idx]
                        p_te = seed_preds_store[primary_model]["test"][s_idx]
                        res = ctrl.run_stream(p_ca, y_ca, p_te, y_te, alpha=alpha, delay=tau)
                        seed_runs.append(evaluate_conformal_stream(y_te, res))
                    conf_table[setting_key][ctrl.name] = {
                        k_c: {
                            "mean": float(np.nanmean([x[k_c] for x in seed_runs])),
                            "std": float(np.nanstd([x[k_c] for x in seed_runs])),
                        }
                        for k_c in ("fnr", "fnr_gap", "fnr_excess", "worst_burst_fnr", "marginal_err", "alarm_rate", "safe_cleared_rate", "cost_r20", "cost_r50", "cost_r100")
                    }

        ds_entry["conformal"] = conf_table
        tabular_summary[key] = ds_entry

        # Print headline check at default delay, alpha=0.10
        hk = f"tau{int(b.default_delay)}_a10"
        d_fnr = conf_table[hk]["DARC-PID (Ours)"]["fnr"]["mean"]
        m_fnr = conf_table[hk]["Marginal-ACI"]["fnr"]["mean"]
        s_fnr = conf_table[hk]["MondrianCP (Static)"]["fnr"]["mean"]
        pr_m = ds_entry["models"][primary_model]["pr_auc"]["mean"]
        print(
            f"  [DONE] {key:18s} | {primary_model} PR-AUC={pr_m:.3f} | "
            f"FNR@a=0.10,tau={b.default_delay}: MargACI={m_fnr:.3f}, StaticMond={s_fnr:.3f}, DARC-PID={d_fnr:.3f} | {time.time()-t_d:.1f}s",
            flush=True,
        )

    (out_dir / "phase2_tabular_results.json").write_text(json.dumps(tabular_summary, indent=2), encoding="utf-8")
    print(f"\n=== ALL PHASE 1+2 COMPLETE in {time.time() - t0:.1f}s ===", flush=True)


if __name__ == "__main__":
    main()
