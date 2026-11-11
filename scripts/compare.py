"""Compare corrected runs against the raw photos and the clean upper bound.

    python scripts/compare.py --subset main --runs identity rotate rectify

For each run X (paired on the same photos as `raw`):
  accuracy / consistency      official WildDoc aggregates
  delta                       Acc_X - Acc_raw (points), with bootstrap 95% CI over question groups
  gap_recovery                (Acc_X - Acc_raw) / (Acc_clean - Acc_raw)
  harm_rate                   share of photos correct on raw that become wrong after X
  help_rate                   share of photos wrong on raw that become correct after X
  mcnemar_p                   exact McNemar test on the paired 0/1 outcomes

Accuracies here are micro-averaged over photos within each benchmark; the
official TableVQA number (macro over its 4 subsets) is reported in summary.csv.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import binomtest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def load(subset: str, run: str) -> pd.DataFrame:
    df = pd.read_csv(ROOT / "results" / subset / run / "scored.csv", dtype={"qid": str})
    return df[["index", "group", "bench", "subset", "capture", "score"]]


def mcnemar_p(b: int, c: int) -> float:
    return 1.0 if b + c == 0 else binomtest(b, b + c, 0.5).pvalue


def bootstrap_delta(paired: pd.DataFrame, n_boot: int, seed: int) -> tuple[float, float]:
    # resample whole question groups so the 4 captures stay together
    g = paired.groupby("group")[["score_raw", "score_x"]].agg(["sum", "count"])
    raw_sum, x_sum, cnt = g[("score_raw", "sum")].to_numpy(), g[("score_x", "sum")].to_numpy(), \
        g[("score_raw", "count")].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(g), size=(n_boot, len(g)))
    d = (x_sum[idx].sum(1) - raw_sum[idx].sum(1)) / cnt[idx].sum(1) * 100
    return tuple(np.percentile(d, [2.5, 97.5]))


def compare(subset: str, runs: list, baseline: str, clean: str, n_boot: int, seed: int) -> pd.DataFrame:
    raw = load(subset, baseline)
    clean_df = load(subset, clean) if (ROOT / "results" / subset / clean).exists() else None
    rows = []
    for run in runs:
        x = load(subset, run)
        paired = raw.merge(x[["index", "score"]], on="index", suffixes=("_raw", "_x"))
        for bench, p in [("all", paired)] + list(paired.groupby("bench")):
            acc_raw, acc_x = p.score_raw.mean() * 100, p.score_x.mean() * 100
            harm = ((p.score_raw == 1) & (p.score_x == 0)).sum()
            helped = ((p.score_raw == 0) & (p.score_x == 1)).sum()
            gap = np.nan
            if clean_df is not None:
                c = clean_df[clean_df.group.isin(p.group)] if bench == "all" else \
                    clean_df[(clean_df.bench == bench) & clean_df.group.isin(p.group)]
                acc_clean = c.score.mean() * 100
                if acc_clean > acc_raw:
                    gap = (acc_x - acc_raw) / (acc_clean - acc_raw)
            lo, hi = bootstrap_delta(p, n_boot, seed)
            rows.append({
                "run": run, "bench": bench, "n": len(p),
                "acc_raw": acc_raw, "acc_x": acc_x, "delta": acc_x - acc_raw,
                "ci_lo": lo, "ci_hi": hi, "gap_recovery": gap,
                "harm_rate": harm / max((p.score_raw == 1).sum(), 1),
                "help_rate": helped / max((p.score_raw == 0).sum(), 1),
                "mcnemar_p": mcnemar_p(int(helped), int(harm)),
            })
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="main")
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--baseline", default="raw")
    ap.add_argument("--clean", default="clean_raw")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    res = compare(args.subset, args.runs, args.baseline, args.clean, args.n_boot, args.seed)
    out = ROOT / "results" / args.subset / "comparison.csv"
    res.to_csv(out, index=False)
    pd.set_option("display.width", 200)
    print(res.round(3).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
