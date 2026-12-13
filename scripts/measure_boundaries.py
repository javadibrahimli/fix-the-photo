"""Reproducible stress test with known page boundaries in photo coordinates."""

import argparse
import csv
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bbl.preprocess.geometry import detect_page  # noqa: E402
from bbl.preprocess.synthetic import create_demo_page  # noqa: E402
from scripts.eval_corners import corner_errors, overlap  # noqa: E402


def scenes(count, seed):
    rng = np.random.default_rng(seed)
    page = create_demo_page()
    src = np.float32([[0, 0], [649, 0], [649, 899], [0, 899]])
    h, w = 600, 520
    y, x = np.indices((h, w), dtype=np.float32)
    for i in range(count):
        q = np.float32([[95, 70], [425, 70], [425, 530], [95, 530]])
        q += rng.uniform(-56, 56, q.shape)
        mat = cv2.getPerspectiveTransform(src, q)
        kind = i % 4
        bg = [55, 155, 210, 100][kind] + rng.uniform(-12, 12)
        grain = 14 * np.sin(x * 0.33 + y * 0.07) if kind == 2 else 0
        im = np.full((h, w, 3), bg, np.float32)
        im += np.expand_dims(grain, -1)
        if kind == 3:
            cv2.rectangle(im, (15, 18), (490, 580), (180, 160, 155), 5)
        mask = cv2.warpPerspective(np.ones(page.shape[:2], np.float32), mat, (w, h))
        im *= 1 - mask[..., None]
        im += cv2.warpPerspective(page, mat, (w, h))
        im *= (1 - rng.uniform(0.02, 0.32) * x / w)[..., None]
        im += rng.normal(0, 3, (h, w, 1))
        im = cv2.GaussianBlur(im, (5, 5), rng.uniform(0.5, 1.6))
        yield kind, np.uint8(im.clip(0, 255)), q


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=813)
    parser.add_argument("--count", type=int, default=100)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["id", "scene", "found", "iou", "mean_pct", "max_pct"])
    for i, (kind, image, gt) in enumerate(scenes(args.count, args.seed)):
        result, _ = detect_page(image)
        row = [i, kind, result["found"]]
        if result["found"]:
            pred = np.float32(result["corners"])
            errors = corner_errors(pred, gt) * 100 / np.hypot(*image.shape[:2])
            row.extend([overlap(pred, gt)[0], errors.mean(), errors.max()])
        else:
            row.extend(["", "", ""])
        out.writerow(row)
