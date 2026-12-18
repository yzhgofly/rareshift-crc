"""Colab Pro A100 CLI driver for Phase 3B Multimodal PTB-XL (12-Lead Raw ECG + Clinical Tabular)."""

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
OUT = WORK / "out_phase3b_mm"
CACHE = WORK / "data_cache"

print(f"[colab-a100] Starting Phase 3B Multimodal PTB-XL in {os.getcwd()}", flush=True)
if REPO.exists():
    subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/yzhgofly/rareshift-crc.git", str(REPO)], check=True)

# Install lightweight dependencies (wfdb, lightgbm, xgboost, catboost) if missing
subprocess.run(
    [sys.executable, "-m", "pip", "install", "-q", "wfdb", "lightgbm", "xgboost", "catboost"],
    check=True,
)

stop_hb = threading.Event()


def _heartbeat() -> None:
    while not stop_hb.wait(45.0):
        print(f"[heartbeat-a100] alive elapsed={time.time()-t0:.0f}s", flush=True)


hb = threading.Thread(target=_heartbeat, daemon=True)
hb.start()

try:
    env = os.environ.copy()
    env["RARESHIFT_OUT"] = str(OUT)
    env["RARESHIFT_CACHE"] = str(CACHE)
    env["RARESHIFT_MM_EPOCHS"] = "22"
    env["PYTHONUNBUFFERED"] = "1"

    proc = subprocess.Popen(
        [sys.executable, str(REPO / "scripts" / "run_phase3b_ptbxl_multimodal_a100.py")],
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
        raise RuntimeError(f"run_phase3b_ptbxl_multimodal_a100.py failed with exit code {ret}")

    tar_path = WORK / "out_phase3b_mm.tar.gz"
    with tarfile.open(tar_path, "w:gz") as tf:
        tf.add(OUT, arcname="out_phase3b_mm")
    print(f"[colab-a100] PHASE3B_TAR_READY: {tar_path} ({tar_path.stat().st_size} bytes) in {time.time()-t0:.1f}s", flush=True)
finally:
    stop_hb.set()
