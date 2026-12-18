"""Colab Pro High-RAM CPU driver: runs Phase 1-2 (Manifest, Theory, Leakage Audit, 5-seed GBDT Zoo)
and Phase 4 (Cross-Family Tabular+Deep Fusion, Friedman-Nemenyi, 6 Vector Figures) in one fast cloud pass.
"""

import os
import subprocess
import sys
import tarfile
import threading
import time
from pathlib import Path

t0 = time.time()
WORK = Path("/content")
REPO = WORK / "rareshift-crc"
OUT12 = WORK / "out_phase12"
OUT3 = WORK / "out_phase3"
OUT4 = WORK / "out_phase4"
CACHE = WORK / "data_cache"

_stop_hb = threading.Event()
def _heartbeat() -> None:
    while not _stop_hb.wait(45.0):
        print(f"[heartbeat] alive elapsed={time.time()-t0:.0f}s", flush=True)

hb_thread = threading.Thread(target=_heartbeat, daemon=True)
hb_thread.start()

print(f"[colab-cpu] Starting Phase 1-2 + Phase 4 in {os.getcwd()}", flush=True)
# Ensure lightgbm, xgboost, catboost installed
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "lightgbm", "xgboost", "catboost"],
    check=True,
)

if REPO.exists():
    subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/yzhgofly/rareshift-crc.git", str(REPO)], check=True)

# Unpack uploaded Phase 3 Deep TS OOT predictions
p3_tar = WORK / "out_phase3.tar.gz"
if p3_tar.exists():
    with tarfile.open(p3_tar, "r:gz") as tf:
        tf.extractall(WORK)
    print(f"[colab-cpu] Extracted {p3_tar} -> {OUT3}", flush=True)
else:
    print("[colab-cpu] WARNING: out_phase3.tar.gz not found!", flush=True)

env = os.environ.copy()
env["RARESHIFT_OUT"] = str(OUT12)
env["RARESHIFT_CACHE"] = str(CACHE)
env["RARESHIFT_P12"] = str(OUT12)
env["RARESHIFT_P3"] = str(OUT3)
env["RARESHIFT_P4"] = str(OUT4)
env["PYTHONUNBUFFERED"] = "1"

def _run_stream(script_path: Path) -> None:
    proc = subprocess.Popen(
        [sys.executable, str(script_path)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        print(line, end="", flush=True)
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"{script_path.name} failed with exit code {ret}")

print("\n[colab-cpu] === Running Phase 1-2 ===", flush=True)
_run_stream(REPO / "scripts" / "run_phase1_phase2_kaggle.py")

print("\n[colab-cpu] === Running Phase 4 (Cross-Family Fusion + 6 Vector Figures) ===", flush=True)
_run_stream(REPO / "scripts" / "run_phase4_eval_figs.py")

tar_out = WORK / "out_phase124.tar.gz"
with tarfile.open(tar_out, "w:gz") as tf:
    tf.add(OUT12, arcname="out_phase12")
    tf.add(OUT4, arcname="out_phase4")
_stop_hb.set()
print(f"[colab-cpu] PHASE124_TAR_READY: {tar_out} ({tar_out.stat().st_size} bytes) in {time.time()-t0:.1f}s", flush=True)
