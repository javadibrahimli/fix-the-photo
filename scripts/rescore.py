"""Re-score finished runs from their predictions, without the GPU or the model.

    python scripts/rescore.py --subset main            # every run of the subset
    python scripts/rescore.py --subset main raw crop   # selected runs

Use this after a change to bbl/scoring.py. It rewrites scored.csv and summary.csv
and leaves predictions.jsonl and config.json untouched.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.data import SUBSET_DIR  # noqa: E402
from bbl.runs import write_scores  # noqa: E402

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="main")
    ap.add_argument("runs", nargs="*")
    args = ap.parse_args()
    base = ROOT / "results" / args.subset
    runs = args.runs or sorted(p.parent.name for p in base.glob("*/predictions.jsonl"))
    all_rows = pd.read_csv(SUBSET_DIR / f"{args.subset}.csv", dtype={"answer": str, "qid": str})
    for run in runs:
        cfg = json.loads((base / run / "config.json").read_text())
        rows = all_rows[all_rows["capture"] == 1] if cfg.get("source") == "clean" else all_rows
        print(f"== {run}")
        print(write_scores(rows, base / run).round(2).to_string(index=False))
