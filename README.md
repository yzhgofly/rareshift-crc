# RareShift-CRC

**Leakage-Proof Benchmarking and Delay-Aware Minority-Class Conformal Risk Control (`DARC-PID`) for Non-Stationary High-Stakes Time Series**

[![CI](https://github.com/yzhgofly/rareshift-crc/actions/workflows/ci.yml/badge.svg)](https://github.com/yzhgofly/rareshift-crc/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

## Overview

`rareshift-crc` provides:
1. **DARC-PID (`DARCPIDController`)**: Delay-Aware Rare-Event Conformal PID risk control combining constant-gain delayed minority integral control (exact deterministic finite-sample FNR bound under arbitrary shift and bounded operational label delay $\tau_{\max}$), a bounded label-free fast covariate/score-shift proportional-derivative detector, in-flight pending-event compensation, multi-expert Hedge step-size aggregation, and cost-asymmetric three-zone operational abstention (`Safe / Monitor / Alert`).
2. **8 SOTA Conformal & Uncertainty Baselines**: `Uncalibrated-0.5`, `SplitCP (Marginal)`, `MondrianCP (Static)`, `NexCP`, `Marginal-ACI`, `Conformal-PID (Marginal)`, `Minority-ACI (Naive)`, and `DtACI-Minority`, plus 3 ablation variants.
3. **4-Axis Leakage Audit Harness (`rareshift.leakage`)**: Quantifies evaluation inflation across Random vs. Chronological splits, Pre-Split vs. In-Fold SMOTE vs. Cost-Sensitive training, Global vs. Causal scaling, and Zero-Delay vs. Delayed deployment.
4. **6-Domain Open Real-World Benchmark (`RareShift-Bench`)**:
   - Aerospace Prognostics: NASA C-MAPSS (`FD002`, `FD004`)
   - Clinical Cardiology: PTB-XL 12-Lead Clinical ECG (PhysioNet CC-BY 4.0)
   - Financial Forensics: Elliptic Bitcoin Temporal Dataset (step-43 regime shock)
   - Industrial CPS: SKAB Industrial Valve/Pump Anomaly Benchmark
   - Cloud Infrastructure: eBay PSM Pooled Server Metrics
   - Geohazards / Induced Seismicity: USGS Oklahoma Multi-Year Induced Seismicity Catalog + UCI Polish Coal-Mine Seismic Bumps

## Installation

```bash
pip install -e ".[tabular,deep,viz,dev]"
pytest -v tests/
```

## Quick Start

```python
from rareshift import DARCPIDController, evaluate_conformal_stream

ctrl = DARCPIDController(gamma0=0.05)
res = ctrl.run_stream(cal_probs, cal_labels, test_probs, test_labels, alpha=0.10, delay=10)
metrics = evaluate_conformal_stream(test_labels, res)
print(metrics["fnr"], metrics["alarm_rate"], metrics["cost_r20"])
```
