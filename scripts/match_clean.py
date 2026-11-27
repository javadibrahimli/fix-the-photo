"""Reference geometry for every photo, by registering it to its clean source image.

    python scripts/match_clean.py --subset dev

ChartQA and TableVQA photos are pictures of known clean images. SIFT keypoints,
Lowe's ratio test and a RANSAC homography (clean -> photo) give, without any
hand labelling:

    content_quad   where the four corners of the clean image lie in the photo
    rotation_cw    the clockwise quarter turn that makes the photo upright
    angle_deg      in-plane angle of the clean image's top edge in the photo

The homography is accepted only with enough inliers and a convex, non-degenerate
quadrilateral; rejected matches (e.g. strongly crumpled paper) get valid=False
and should be left out of any accuracy computed from this file. The content quad
is the printed content, not the paper edge.
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.data import SUBSET_DIR, clean_image_path, image_path  # noqa: E402

MIN_INLIERS = 30
WORK_SIDE = 1600


def _small(img: np.ndarray, side: int) -> tuple[np.ndarray, float]:
    s = min(1.0, side / max(img.shape[:2]))
    if s == 1.0:
        return img, 1.0
    return cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA), s


def register(photo: np.ndarray, clean: np.ndarray, sift) -> dict:
    p, sp = _small(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), WORK_SIDE)
    c, sc = _small(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), WORK_SIDE)
    kc, dc = sift.detectAndCompute(c, None)
    kp, dp = sift.detectAndCompute(p, None)
    out = dict(valid=False, inliers=0, matches=0)
    if dc is None or dp is None or len(kc) < 8 or len(kp) < 8:
        return dict(out, reason="too_few_keypoints")
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dc, dp, k=2)
    good = [m for m, n in (x for x in pairs if len(x) == 2) if m.distance < 0.75 * n.distance]
    out["matches"] = len(good)
    if len(good) < MIN_INLIERS:
        return dict(out, reason="too_few_matches")
    src = np.float32([kc[m.queryIdx].pt for m in good]) / sc
    dst = np.float32([kp[m.trainIdx].pt for m in good]) / sp
    H, mask = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0 / sp, maxIters=5000, confidence=0.999)
    if H is None:
        return dict(out, reason="no_homography")
    inliers = int(mask.sum())
    h, w = clean.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])[None], H)[0]
    area = cv2.contourArea(corners) / (photo.shape[0] * photo.shape[1])
    top = corners[1] - corners[0]
    angle = float(np.degrees(np.arctan2(top[1], top[0])))
    rotation_cw = int((-round(angle / 90) * 90) % 360)
    convex = bool(cv2.isContourConvex(np.int32(corners).reshape(-1, 1, 2)))
    valid = inliers >= MIN_INLIERS and convex and 0.02 < area < 1.5
    return dict(
        out, valid=bool(valid), inliers=inliers, area_fraction=round(float(area), 4),
        angle_deg=round(angle, 2), rotation_cw=rotation_cw,
        content_quad=json.dumps(np.round(corners, 1).tolist()),
        reason="ok" if valid else ("few_inliers" if inliers < MIN_INLIERS else "degenerate_quad"),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="dev")
    ap.add_argument("--limit", type=int, default=None, help="first N photos only")
    args = ap.parse_args()
    rows = pd.read_csv(SUBSET_DIR / f"{args.subset}.csv")
    if args.limit:
        rows = rows.head(args.limit)
    sift = cv2.SIFT_create(nfeatures=4000)
    out, cache = [], {}
    for k, r in enumerate(rows.itertuples(index=False), 1):
        if r.group not in cache:
            cache = {r.group: cv2.imread(str(clean_image_path(r.group)))}
        rec = register(cv2.imread(str(image_path(r.index))), cache[r.group], sift)
        out.append(dict(index=r.index, group=r.group, bench=r.bench, subset=r.subset, capture=r.capture, **rec))
        if k % 50 == 0:
            print(f"  {k}/{len(rows)}", flush=True)
    df = pd.DataFrame(out)
    dest = ROOT / "results" / args.subset / "clean_match.csv"
    dest.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(dest, index=False, lineterminator="\n")
    print(f"valid registrations: {df.valid.mean() * 100:.1f}%")
    print(df.groupby(["bench", "subset"]).valid.mean().mul(100).round(1).to_string())
    print("\nrotation needed (valid only):")
    print(pd.crosstab(df[df.valid].bench, df[df.valid].rotation_cw).to_string())
    print(f"-> {dest}")


if __name__ == "__main__":
    main()
