"""Choose the page-candidate score weights on labelled corners (Roboflow export).

    python scripts/tune_page_detector.py --data "<Roboflow export folder>"

Runs the detector once per photo with candidate logging, then replays the
selection rule (rank by weighted score, merge near-duplicates, abstain when the
runner-up is close, accept above a threshold) for every setting in a small grid.
Settings are ranked on `train` by  correct - 2 x wrong  (a wrong page is worse
than leaving the photo unchanged); the chosen one is then reported on the
held-out `valid` + `test` photos. Nothing here looks at WildDoc.
"""
import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess import scan  # noqa: E402
from scripts.eval_corners import overlap, read_label  # noqa: E402


def collect(data: Path, splits: list) -> list:
    photos = []
    for split in splits:
        for f in sorted((data / split / "images").glob("*.jpg")):
            im = cv2.imread(str(f))
            h, w = im.shape[:2]
            scan.CANDIDATE_LOG = []
            scan.detect_page(im)
            log = scan.CANDIDATE_LOG[0]
            scan.CANDIDATE_LOG = None
            gt = read_label(data / split / "labels" / (f.stem + ".txt"), w, h)
            cands = []
            for c in log["candidates"]:
                corners = (np.array(c["corners"]) + 0.5) * log["scale"] - 0.5
                cands.append(dict(work=np.array(c["corners"]), f=c["features"], iou=overlap(corners, gt)[0]))
            photos.append(dict(split=split, d=log["d"], cands=cands))
    return photos


def select(photo: dict, weights: dict, accept: float, margin: float):
    """IoU of the accepted candidate, or None when the rule abstains."""
    ranked = sorted(photo["cands"], key=lambda c: -sum(weights[k] * v for k, v in c["f"].items()))
    distinct = []
    for c in ranked:
        if all(np.mean(np.linalg.norm(c["work"] - o["work"], axis=1)) / photo["d"] > 0.065 for o in distinct):
            distinct.append(c)
    if not distinct:
        return None
    s = [sum(weights[k] * v for k, v in c["f"].items()) for c in distinct[:2]]
    if s[0] < accept or (len(s) > 1 and s[0] - s[1] < margin):
        return None
    return distinct[0]["iou"]


def evaluate(photos: list, weights: dict, accept: float, margin: float) -> dict:
    res = [select(p, weights, accept, margin) for p in photos]
    acc = [r for r in res if r is not None]
    n = len(photos)
    correct = sum(r >= 0.9 for r in acc)
    wrong = sum(r < 0.8 for r in acc)
    return dict(accepted=len(acc) / n * 100, correct=correct / n * 100, wrong=wrong / n * 100,
                wrong_of_accepted=wrong / max(len(acc), 1) * 100, objective=(correct - 2 * wrong) / n * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True)
    args = ap.parse_args()
    photos = collect(args.data, ["train", "valid", "test"])
    train = [p for p in photos if p["split"] == "train"]
    held = [p for p in photos if p["split"] != "train"]
    base = dict(scan.PAGE_SCORE_WEIGHTS)
    rows = []
    for area, paper, contrast, accept in itertools.product(
        [0.0, 0.1, 0.25], [0.0, 0.15, 0.3, 0.45], [0.15, 0.27], np.arange(0.45, 0.86, 0.05)
    ):
        w = dict(base, area=area, paper=paper, contrast=contrast)
        r = evaluate(train, w, accept, scan.PAGE_AMBIGUITY_MARGIN)
        rows.append(dict(area=area, paper=paper, contrast=contrast, accept=round(accept, 2), **r))
    grid = pd.DataFrame(rows).sort_values("objective", ascending=False)
    print("best settings on train:")
    print(grid.head(8).round(2).to_string(index=False))
    best = grid.iloc[0]
    chosen = dict(base, area=best.area, paper=best.paper, contrast=best.contrast)
    print("\nheld-out valid+test (150 photos):")
    for name, w, a in [("current", base, scan.PAGE_ACCEPT_SCORE), ("chosen", chosen, best.accept)]:
        r = evaluate(held, w, a, scan.PAGE_AMBIGUITY_MARGIN)
        print(f"  {name:8s}", {k: round(v, 1) for k, v in r.items()}, json.dumps({k: round(float(v), 2) for k, v in w.items()}), "accept", round(float(a), 2))
    out = ROOT / "results" / "corners" / "tuning_grid.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    grid.to_csv(out, index=False, lineterminator="\n")
    print(f"-> {out}")


if __name__ == "__main__":
    main()
