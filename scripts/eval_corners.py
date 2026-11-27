"""Score the page detector against hand-labelled page corners.

    python scripts/eval_corners.py --data "<folder of the Roboflow export>" --split valid test
    python scripts/eval_corners.py --data ... --split train      # for tuning

The labels are the Roboflow "Paper Corner Detection" export (v2, YOLOv8 keypoint
format: one object per image, 4 corner keypoints), downloaded separately from
https://universe.roboflow.com/yolov8-paper/paper-corner-detection-axcjx/dataset/2 .
The images are not part of this repository. Tune on `train`, report `valid`+`test`:
`train` contains two augmented copies (blur, salt-and-pepper noise) of each source.

Reported per photo: whether a page was accepted, IoU of the detected and labelled
quadrilaterals, the corner error as % of the image diagonal, and how much of the
true page lies inside the detected one (coverage below 1 means content was cut).
"""
import argparse
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess.scan import detect_page  # noqa: E402


def read_label(path: Path, w: int, h: int) -> np.ndarray:
    v = list(map(float, path.read_text().split()))
    return np.array([[v[5 + 3 * k] * w, v[6 + 3 * k] * h] for k in range(4)])


def corner_errors(pred: np.ndarray, gt: np.ndarray) -> np.ndarray:
    """Per-corner distances under the best cyclic correspondence (either direction)."""
    best = None
    for p in (pred, pred[::-1]):
        for k in range(4):
            e = np.linalg.norm(np.roll(p, k, axis=0) - gt, axis=1)
            if best is None or e.mean() < best.mean():
                best = e
    return best


def overlap(pred: np.ndarray, gt: np.ndarray) -> tuple[float, float]:
    a, b = cv2.convexHull(np.float32(pred)), cv2.convexHull(np.float32(gt))
    inter, _ = cv2.intersectConvexConvex(a, b)
    union = cv2.contourArea(a) + cv2.contourArea(b) - inter
    return (inter / union if union > 0 else 0.0), inter / max(cv2.contourArea(b), 1e-6)


def evaluate(data: Path, splits: list) -> pd.DataFrame:
    rows = []
    for split in splits:
        for f in sorted((data / split / "images").glob("*.jpg")):
            im = cv2.imread(str(f))
            h, w = im.shape[:2]
            gt = read_label(data / split / "labels" / (f.stem + ".txt"), w, h)
            t = time.perf_counter()
            page, _ = detect_page(im)
            rec = dict(split=split, file=f.name, found=page["found"], reason=page["reason"],
                       score=page["score"], seconds=time.perf_counter() - t)
            if page["found"]:
                pred = np.asarray(page["corners"])
                e = corner_errors(pred, gt) / np.hypot(w, h) * 100
                rec["iou"], rec["coverage"] = overlap(pred, gt)
                rec.update(err_mean=e.mean(), err_max=e.max())
            rows.append(rec)
    return pd.DataFrame(rows)


def summary(df: pd.DataFrame) -> dict:
    acc = df[df.found]
    return {
        "photos": len(df),
        "accepted_%": df.found.mean() * 100,
        "correct_%_of_all (IoU>=0.9)": (acc.iou >= 0.9).sum() / len(df) * 100,
        "wrong_%_of_accepted (IoU<0.8)": (acc.iou < 0.8).mean() * 100 if len(acc) else np.nan,
        "content_cut_%_of_accepted (coverage<0.95)": (acc.coverage < 0.95).mean() * 100 if len(acc) else np.nan,
        "median_corner_err_%diag": acc.err_mean.median(),
        "median_seconds": df.seconds.median(),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=Path, required=True, help="Roboflow export folder (contains train/ valid/ test/)")
    ap.add_argument("--split", nargs="+", default=["valid", "test"])
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "corners" / "roboflow.csv")
    args = ap.parse_args()
    df = evaluate(args.data, args.split)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(args.out, index=False, lineterminator="\n")
    for k, v in summary(df).items():
        print(f"  {k:45s} {v:8.2f}" if isinstance(v, float) else f"  {k:45s} {v}")
    print(f"-> {args.out}")


if __name__ == "__main__":
    main()
