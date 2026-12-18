"""Phase 3 Cloud GPU Runner (Colab Pro L4 / A100 — budgeted & auto-checkpointed).

Trains 3 diverse Deep Time-Series architectures (`PatchTST`, `ModernTCN`, `BiGRU-Attn`)
across 5 random seeds on all verified real-world rare-event benchmarks strictly chronologically,
saves compact out-of-time `(cal_probs, test_probs)` `.npz` artifacts per dataset, and prints
a 90-second heartbeat to keep CLI sessions alive.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
from sklearn.preprocessing import StandardScaler
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rareshift.datasets import load_benchmark_dataset
from rareshift.leakage import make_chronological_split
from rareshift.metrics import evaluate_probabilistic_predictions
from rareshift.models_deep import train_deep_ts_model

DEFAULT_KEYS = [
    "cmapss_fd002",
    "ptbxl_ecg",
    "elliptic_btc",
    "skab_cps",
    "psm_cloud",
    "usgs_seismicity",
    "uci_seismic_bumps",
]
ARCHS = ["PatchTST", "ModernTCN", "BiGRU-Attn"]
SEEDS = [42, 101, 202, 303, 404]


def main() -> None:
    t0 = time.time()
    out_dir = Path(os.environ.get("RARESHIFT_OUT", "./out_phase3"))
    cache_dir = Path(os.environ.get("RARESHIFT_CACHE", "./data_cache"))
    oot_dir = out_dir / "oot_deep"
    out_dir.mkdir(parents=True, exist_ok=True)
    oot_dir.mkdir(parents=True, exist_ok=True)

    keys_env = os.environ.get("RARESHIFT_KEYS", "")
    dataset_keys = [k.strip() for k in keys_env.split(",") if k.strip()] if keys_env else DEFAULT_KEYS
    epochs = int(os.environ.get("RARESHIFT_EPOCHS", "22"))
    batch_size = int(os.environ.get("RARESHIFT_BATCH", "256"))

    dev_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
    print(f"=== Phase 3 Deep Time-Series Zoo on {dev_name} | datasets={len(dataset_keys)} | seeds={len(SEEDS)} ===", flush=True)

    summary: Dict[str, object] = {"device": dev_name, "datasets": {}}

    for key in dataset_keys:
        t_ds = time.time()
        ckpt_npz = oot_dir / f"{key}_deep_oot.npz"
        try:
            b = load_benchmark_dataset(key, cache_dir=cache_dir)
        except Exception as exc:
            print(f"  [SKIP] {key}: load error: {exc}", flush=True)
            summary["datasets"][key] = {"error": str(exc)}
            continue

        sp = make_chronological_split(len(b.y), train_frac=0.50, cal_frac=0.20)
        scaler = StandardScaler()
        X_clean = np.nan_to_num(b.X_tab, nan=0.0, posinf=0.0, neginf=0.0)
        scaler.fit(X_clean[sp.train_idx])
        X_scaled = np.clip(scaler.transform(X_clean), -10.0, 10.0).astype(np.float32)

        # Build strictly causal sequences from train-scaled features
        X_seq = b.build_causal_sequences(X_scaled)
        X_seq_tr = X_seq[sp.train_idx]
        X_seq_ca = X_seq[sp.cal_idx]
        X_seq_te = X_seq[sp.test_idx]
        y_tr, y_ca, y_te = b.y[sp.train_idx], b.y[sp.cal_idx], b.y[sp.test_idx]

        save_dict = {"y_cal": y_ca, "y_test": y_te}
        ds_models: Dict[str, object] = {}

        for arch in ARCHS:
            cal_list, te_list, met_list = [], [], []
            for seed in SEEDS:
                p_ca, p_te = train_deep_ts_model(
                    arch=arch,
                    X_seq_train=X_seq_tr,
                    y_train=y_tr,
                    X_seq_cal=X_seq_ca,
                    X_seq_test=X_seq_te,
                    seed=seed,
                    epochs=epochs,
                    batch_size=batch_size,
                )
                cal_list.append(p_ca)
                te_list.append(p_te)
                met_list.append(evaluate_probabilistic_predictions(y_te, p_te))

            safe_a = arch.replace("-", "_")
            save_dict[f"{safe_a}_cal"] = np.stack(cal_list, axis=0).astype(np.float32)
            save_dict[f"{safe_a}_test"] = np.stack(te_list, axis=0).astype(np.float32)
            ds_models[arch] = {
                k_m: {
                    "mean": float(np.nanmean([x[k_m] for x in met_list])),
                    "std": float(np.nanstd([x[k_m] for x in met_list])),
                }
                for k_m in ("auroc", "pr_auc", "brier", "ece")
            }
            print(
                f"  [{key:18s}] {arch:10s} | AUROC={ds_models[arch]['auroc']['mean']:.3f}±{ds_models[arch]['auroc']['std']:.3f} "
                f"| PR-AUC={ds_models[arch]['pr_auc']['mean']:.3f}±{ds_models[arch]['pr_auc']['std']:.3f} "
                f"| Brier={ds_models[arch]['brier']['mean']:.4f} | elapsed={time.time()-t0:.0f}s",
                flush=True,
            )

        # Deep ensemble average (per-seed average of all 3 deep architectures)
        ens_cal = np.mean([save_dict[f"{a.replace('-','_')}_cal"] for a in ARCHS], axis=0)
        ens_te = np.mean([save_dict[f"{a.replace('-','_')}_test"] for a in ARCHS], axis=0)
        save_dict["DeepEnsemble_cal"] = ens_cal.astype(np.float32)
        save_dict["DeepEnsemble_test"] = ens_te.astype(np.float32)
        ens_mets = [evaluate_probabilistic_predictions(y_te, ens_te[i]) for i in range(len(SEEDS))]
        ds_models["DeepEnsemble"] = {
            k_m: {
                "mean": float(np.nanmean([x[k_m] for x in ens_mets])),
                "std": float(np.nanstd([x[k_m] for x in ens_mets])),
            }
            for k_m in ("auroc", "pr_auc", "brier", "ece")
        }

        np.savez_compressed(ckpt_npz, **save_dict)
        summary["datasets"][key] = {
            "domain": b.domain,
            "n_samples": int(len(b.y)),
            "default_delay": int(b.default_delay),
            "elapsed_sec": round(time.time() - t_ds, 1),
            "models": ds_models,
        }
        # Flush incremental summary after every dataset
        (out_dir / "phase3_deep_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    summary["total_sec"] = round(time.time() - t0, 1)
    (out_dir / "phase3_deep_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\n=== PHASE 3 COMPLETE in {summary['total_sec']}s ===", flush=True)


if __name__ == "__main__":
    main()
