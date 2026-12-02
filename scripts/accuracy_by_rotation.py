"""Accuracy of a run split by how the photo is rotated (from scripts/match_clean.py).

    python scripts/accuracy_by_rotation.py --subset main --runs raw

Only photos whose registration to the clean image is valid are counted. The
rotation is the clockwise quarter turn that would make the photo upright, so 0
means the photo is already upright. Uses the format-robust score by default,
which separates reading errors from the ChartQA '%' formatting artifact.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare import METRICS  # noqa: E402


def table(subset: str, run: str, metric: str) -> pd.DataFrame:
    match = pd.read_csv(ROOT / "results" / subset / "clean_match.csv")
    scored = pd.read_csv(ROOT / "results" / subset / run / "scored.csv", dtype={"qid": str})
    df = scored.merge(match[["index", "valid", "rotation_cw"]], on="index")
    df = df[df.valid]
    df["upright"] = np.where(df.rotation_cw == 0, "upright", "rotated")
    col = METRICS[metric]
    rows = []
    for bench, part in [("all", df)] + list(df.groupby("bench")):
        for key, g in [("registered", part), ("upright", part[part.upright == "upright"]),
                       ("rotated", part[part.upright == "rotated"])] + \
                [(f"{int(r)} cw", part[part.rotation_cw == r]) for r in (90, 180, 270)]:
            rows.append(dict(run=run, bench=bench, photos=key, n=len(g), accuracy=g[col].mean() * 100))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="main")
    ap.add_argument("--runs", nargs="+", default=["raw"])
    ap.add_argument("--metric", choices=sorted(METRICS), default="format_robust")
    args = ap.parse_args()
    res = pd.concat([table(args.subset, r, args.metric) for r in args.runs])
    out = ROOT / "results" / args.subset / "comparisons" / f"by_rotation_{'_'.join(args.runs)}_{args.metric}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    res.to_csv(out, index=False, lineterminator="\n")
    print(res.pivot_table(index=["run", "bench"], columns="photos", values="accuracy", sort=False).round(1).to_string())
    print(res.pivot_table(index=["run", "bench"], columns="photos", values="n", sort=False).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
