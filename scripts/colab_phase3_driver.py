"""Colab CLI entrypoint for Phase 3 Deep Time-Series training (no __file__ usage)."""

import os
import subprocess
import sys
import tarfile
import time
from pathlib import Path

t0 = time.time()
WORK = Path("/content")
REPO = WORK / "rareshift-crc"
OUT = WORK / "out_phase3"
CACHE = WORK / "data_cache"

print(f"[colab-driver] Starting Phase 3 in {os.getcwd()}", flush=True)
if REPO.exists():
    subprocess.run(["git", "-C", str(REPO), "pull", "--ff-only"], check=True)
else:
    subprocess.run(["git", "clone", "--depth", "1", "https://github.com/yzhgofly/rareshift-crc.git", str(REPO)], check=True)

env = os.environ.copy()
env["RARESHIFT_OUT"] = str(OUT)
env["RARESHIFT_CACHE"] = str(CACHE)
env["RARESHIFT_EPOCHS"] = "22"
env["RARESHIFT_BATCH"] = "256"
env["PYTHONUNBUFFERED"] = "1"

# Stream subprocess output line-by-line so colab exec sees continuous heartbeats
proc = subprocess.Popen(
    [sys.executable, str(REPO / "scripts" / "run_phase3_deep_colab.py")],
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
    raise RuntimeError(f"run_phase3_deep_colab.py failed with exit code {ret}")

tar_path = WORK / "out_phase3.tar.gz"
with tarfile.open(tar_path, "w:gz") as tf:
    tf.add(OUT, arcname="out_phase3")
print(f"[colab-driver] PHASE3_TAR_READY: {tar_path} ({tar_path.stat().st_size} bytes) in {time.time()-t0:.1f}s", flush=True)
