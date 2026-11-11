"""Run every line of a queue file through run_eval.py, stopping at a given time.

    python scripts/run_queue.py configs/night_queue.txt --stop-at 07:30

Meant for the nightly Windows scheduled task. Output goes to results/queue_<date>.log.
"""
import argparse
import os
import subprocess
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from run_eval import past_stop_time  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("queue")
    ap.add_argument("--stop-at", default="07:30")
    args = ap.parse_args()
    started = datetime.now().timestamp()
    env = {**os.environ, "PYTHONUTF8": "1", "HF_HUB_DISABLE_SYMLINKS_WARNING": "1"}
    log = ROOT / "results" / f"queue_{datetime.now():%Y%m%d}.log"
    lines = [l.strip() for l in Path(args.queue).read_text().splitlines()]
    with log.open("a", encoding="utf8") as f:
        for line in (l for l in lines if l and not l.startswith("#")):
            if past_stop_time(args.stop_at, started):
                break
            f.write(f"\n=== {datetime.now():%H:%M} {line}\n"); f.flush()
            cmd = [sys.executable, str(ROOT / "scripts" / "run_eval.py"), *line.split(), "--stop-at", args.stop_at]
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT)
        f.write(f"=== queue finished {datetime.now():%H:%M}\n")
