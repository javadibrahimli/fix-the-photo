import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from scipy.interpolate import RBFInterpolator
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.data import clean_image_path, image_path  # noqa: E402

WORK = 1600


def small(img, side):
    s = min(1.0, side / max(img.shape[:2]))
    return (img if s == 1 else cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)), s


def matches(photo, clean, sift):
    p, sp = small(cv2.cvtColor(photo, cv2.COLOR_BGR2GRAY), WORK)
    c, sc = small(cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY), WORK)
    kc, dc = sift.detectAndCompute(c, None)
    kp, dp = sift.detectAndCompute(p, None)
    pairs = cv2.BFMatcher(cv2.NORM_L2).knnMatch(dc, dp, k=2)
    good = [m for m, n in (x for x in pairs if len(x) == 2) if m.distance < 0.75 * n.distance]
    src = np.float32([kc[m.queryIdx].pt for m in good]) / sc
    dst = np.float32([kp[m.trainIdx].pt for m in good]) / sp
    H, _ = cv2.findHomography(src, dst, cv2.USAC_MAGSAC, 4.0 / sp, maxIters=5000, confidence=0.999)
    return src, dst, H


def similarity(a, b):
    a = cv2.GaussianBlur(cv2.cvtColor(a, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)
    b = cv2.GaussianBlur(cv2.cvtColor(b, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


def warp(photo, clean, src, dst, H):
    ch, cw = clean.shape[:2]
    quad = cv2.perspectiveTransform(np.float32([[0, 0], [cw - 1, 0], [cw - 1, ch - 1], [0, ch - 1]])[None], H)[0]
    s = np.sqrt(cv2.contourArea(quad) / (cw * ch))
    s = float(np.clip(min(s, np.sqrt(photo.shape[0] * photo.shape[1] / (cw * ch))), 0.5, 3.0))
    ow, oh = int(round(cw * s)), int(round(ch * s))
    S_inv = np.diag([1 / s, 1 / s, 1.0])
    flat = cv2.warpPerspective(photo, H @ S_inv, (ow, oh), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                               borderValue=(255, 255, 255))
    diag = float(np.hypot(*photo.shape[:2]))
    pred = cv2.perspectiveTransform(src[None], H)[0]
    res = dst - pred
    keep = np.linalg.norm(res, axis=1) < 0.06 * diag
    src, res = src[keep], res[keep]
    if len(src) >= 12:
        tree = cKDTree(src)
        _, nb = tree.query(src, k=min(9, len(src)))
        local = np.median(res[nb[:, 1:]], axis=1)
        ok = np.linalg.norm(res - local, axis=1) < 0.015 * diag
        src, res = src[ok], res[ok]
    if len(src) < 12:
        return flat, flat, s
    if len(src) > 900:
        idx = np.random.default_rng(0).choice(len(src), 900, replace=False)
        src, res = src[idx], res[idx]
    norm = max(cw, ch)
    rbf = RBFInterpolator(src / norm, res, kernel="thin_plate_spline", smoothing=1e-3, degree=1)
    gx, gy = np.meshgrid(np.linspace(0, cw - 1, 64), np.linspace(0, ch - 1, 64))
    grid = np.stack([gx.ravel(), gy.ravel()], 1).astype(np.float32)
    r = rbf(grid / norm)
    lim = 0.08 * diag
    mag = np.linalg.norm(r, axis=1, keepdims=True)
    r = r * np.minimum(1, lim / np.maximum(mag, 1e-6))
    mapped = cv2.perspectiveTransform(grid[None], H)[0] + r
    mx = cv2.resize(mapped[:, 0].reshape(64, 64).astype(np.float32), (ow, oh), interpolation=cv2.INTER_CUBIC)
    my = cv2.resize(mapped[:, 1].reshape(64, 64).astype(np.float32), (ow, oh), interpolation=cv2.INTER_CUBIC)
    tps = cv2.remap(photo, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(255, 255, 255))
    return flat, tps, s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="dev")
    args = ap.parse_args()
    out = ROOT / "data" / "oracle" / args.subset
    match = pd.read_csv(ROOT / "results" / args.subset / "clean_match.csv")
    for d in ("homography", "tps"):
        (out / d).mkdir(parents=True, exist_ok=True)
    sift = cv2.SIFT_create(nfeatures=4000)
    rows = []
    for k, r in enumerate(match[match.valid].itertuples(index=False), 1):
        photo = cv2.imread(str(image_path(r.index)))
        clean = cv2.imread(str(clean_image_path(r.group)))
        src, dst, H = matches(photo, clean, sift)
        flat, tps, s = warp(photo, clean, src, dst, H)
        ref = cv2.resize(clean, flat.shape[1::-1], interpolation=cv2.INTER_CUBIC)
        sh, st = similarity(flat, ref), similarity(tps, ref)
        if st < sh:
            tps = flat
        cv2.imwrite(str(out / "homography" / f"{r.index}.png"), flat)
        cv2.imwrite(str(out / "tps" / f"{r.index}.png"), tps)
        rows.append(dict(index=r.index, scale=round(s, 2), sim_h=round(sh, 3), sim_tps=round(max(st, sh), 3), tps_used=st >= sh))
        if k % 50 == 0:
            print(k, flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(ROOT / "results" / args.subset / "oracle_warp.csv", index=False, lineterminator="\n")
    print(len(df), "photos | median similarity homography", df.sim_h.median(), "tps", df.sim_tps.median(),
          "| tps better on", round(df.tps_used.mean() * 100, 1), "%")


if __name__ == "__main__":
    main()
