"""Compare paired predictions, including the orientation of the rectified content."""

import csv
import json
import sys
from pathlib import Path
from statistics import median

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess.imaging import order_quad  # noqa: E402
from scripts.measure_geometry import balanced_sample  # noqa: E402


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def need_after_rectify(corners, label):
    """The reference top edge can cross a 45-degree boundary during rectification."""
    if not corners:
        return int(float(label["rotation_cw"])) % 360
    q = order_quad(corners)
    lengths = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    w, h = np.rint(np.maximum(lengths[:2], lengths[2:])).astype(int) - 1
    dst = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    transform = cv2.getPerspectiveTransform(q, dst)
    gt = np.float32(json.loads(label["content_quad"]))
    top = cv2.perspectiveTransform(gt[:2][None], transform)[0]
    dx, dy = top[1] - top[0]
    return (-90 * round(np.degrees(np.arctan2(dy, dx)) / 90)) % 360


def report(rows, key):
    valid = [r for r in rows if r["need"]]
    accepted = [r for r in valid if r["iou"]]
    correct = sum(r[key] == r["need"] for r in valid)
    upright = sum(int(r[key]) == r["target"] for r in valid)
    harmed = sum(r["need"] == "0" and int(r[key]) != r["target"] for r in valid)
    fixed = sum(r["need"] != "0" and int(r[key]) == r["target"] for r in valid)
    print(
        f"{key} N={len(rows)}, registered={len(valid)}, raw label agreement={correct}, "
        f"upright={upright}, harmed={harmed}, fixed={fixed}, "
        f"originally upright={sum(r['need'] == '0' for r in valid)}"
    )
    print(
        "found",
        sum(r["corners"] != "[]" for r in rows),
        "accepted",
        len(accepted),
        "IoU>=.90",
        sum(float(r["iou"]) >= 0.90 for r in accepted),
        "IoU<.80",
        sum(float(r["iou"]) < 0.80 for r in accepted),
        "coverage>=.98",
        sum(float(r["coverage"]) >= 0.98 for r in accepted),
        "median error %",
        median(float(r["error_pct"]) for r in accepted),
    )


def compare(base, name, labels):
    print(name)
    before, after = [read(base / f"{name}-{version}.csv") for version in ("before", "final")]
    for version, rows in (("before", before), ("final", after)):
        print(version)
        if [r["index"] for r in rows] != [r["index"] for r in labels]:
            raise ValueError("Missing or mismatched predictions")
        for r, ref, new in zip(rows, labels, after):
            if r["sha256"] != new["sha256"] or r["need"] != new["need"]:
                raise ValueError(f"Mismatched input or label for {r['index']}")
            if r["need"]:
                r["target"] = need_after_rectify(json.loads(r["corners"]), ref)
        unique = list({r["sha256"]: r for r in rows if r["need"]}.values())
        for key in ["clockwise", "ocr_turn"]:
            if key in rows[0]:
                report(rows, key)
                if len(unique) < len(labels):
                    report(unique, key)
    for key in ("clockwise", "ocr_turn"):
        if key not in after[0] or key not in before[0]:
            continue
        changes = []
        for a, b in zip(before, after):
            if not a["need"]:
                continue
            old, new = int(a[key]) == a["target"], int(b[key]) == b["target"]
            if not old or not new:
                changes.append((a["index"], old, new))
        print(key, "gains", sum(new for _, _, new in changes), "losses", sum(old for _, old, _ in changes))
        print("fixed", [name for name, _, new in changes if new])
        print("regressions", [name for name, old, _ in changes if old])
        print("remaining", [name for name, _, new in changes if not new])


def main():
    base = ROOT / "results" / "geometry"
    compare(base, "dev", read(ROOT / "results/dev/clean_match.csv"))
    compare(base, "main100", balanced_sample(read(ROOT / "results/main/clean_match.csv")))
    for version in ("boundaries-before", "boundaries-final", "validation-before", "validation-final"):
        scenes = read(base / f"{version}.csv")
        accepted = [r for r in scenes if r["iou"]]
        print(
            version,
            len(scenes),
            "found",
            len(accepted),
            "IoU>=.90",
            sum(float(r["iou"]) >= 0.90 for r in accepted),
            "all four within 1%",
            sum(float(r["max_pct"]) <= 1 for r in accepted),
            "median error %",
            median(float(r["mean_pct"]) for r in accepted),
        )


if __name__ == "__main__":
    main()
