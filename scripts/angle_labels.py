import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.data import SUBSET_DIR, clean_image_path, image_path  # noqa: E402

WORK_SIDE = 2400
RATIO = 0.8
TOLERANCE = 20
MIN_VOTES = 15
MIN_SHARE = 0.4
MAX_SECOND = 0.35


def keypoints(sift, im: np.ndarray):
    g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    s = min(1.0, WORK_SIDE / max(g.shape[:2]))
    if s < 1:
        g = cv2.resize(g, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
    return sift.detectAndCompute(g, None)


def angle_vote(row: tuple[str, str]) -> dict:
    # matched keypoints turn with the page: the mode of their orientation difference is the quarter turn
    cv2.setNumThreads(1)
    index, group = row
    sift = cv2.SIFT_create(nfeatures=0)
    kc, dc = keypoints(sift, cv2.imread(str(clean_image_path(group))))
    kp, dp = keypoints(sift, cv2.imread(str(image_path(index))))
    out = dict(index=index, need=-1, votes=0, matches=0)
    if dc is None or dp is None or len(kp) < 8:
        return out
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dc, dp, k=2)
    good = [m for m, n in (x for x in pairs if len(x) == 2) if m.distance < RATIO * n.distance]
    if len(good) < 4:
        return out
    diff = np.array([(kp[m.trainIdx].angle - kc[m.queryIdx].angle) % 360 for m in good])
    votes = np.array([np.sum(np.minimum((diff - c) % 360, 360 - (diff - c) % 360) < TOLERANCE) for c in (0, 90, 180, 270)])
    best, second = int(votes.argmax()), int(np.sort(votes)[-2])
    reliable = votes[best] >= MIN_VOTES and round(votes[best] / len(good), 3) >= MIN_SHARE and second <= MAX_SECOND * votes[best]
    return dict(index=index, need=(360 - 90 * best) % 360 if reliable else -1, votes=int(votes[best]), matches=len(good))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="dev")
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    keep = set(pd.read_csv(SUBSET_DIR / f"{args.subset}.csv")["index"])
    match = pd.read_csv(ROOT / "results" / args.subset / "clean_match.csv")
    match = match[match["index"].isin(keep)]
    registered = match[match.valid]
    rest = match[~match.valid]
    with ProcessPoolExecutor(args.workers) as ex:
        votes = pd.DataFrame(list(ex.map(angle_vote, zip(rest["index"], rest["group"].astype(str)), chunksize=2)))
    voted = votes[votes.need >= 0]
    labels = pd.concat([registered[["index"]].assign(need=registered.rotation_cw.astype(int) % 360, source="registered"),
                        voted[["index", "need"]].assign(source="angle vote")])
    out = ROOT / "results" / args.subset / "orientation_labels.csv"
    labels.to_csv(out, index=False, lineterminator="\n")
    print(f"{len(registered)} registered, {len(voted)} of {len(rest)} others labelled by keypoint angle votes -> {out}")


if __name__ == "__main__":
    main()
