"""Evaluate detected quadrilaterals against the registered clean-image content.

    python -m scripts.eval_content_corners --subset dev --image-dir WildDoc_images_400
    python -m scripts.eval_content_corners --subset main --image-dir WildDoc_images_2000

The reference is the clean image's four corners mapped into each photo by
scripts/match_clean.py. It is the printed-content boundary, not the physical
paper edge, and only valid SIFT registrations are scored.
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
from bbl.preprocess.scan import detect_page  # noqa: E402
from scripts.eval_corners import corner_errors, overlap  # noqa: E402


def image_paths(image_dir: Path) -> dict[str, Path]:
    extensions = {".jpg", ".jpeg", ".png", ".webp"}
    return {
        path.stem: path
        for path in sorted(image_dir.iterdir())
        if path.is_file() and path.suffix.lower() in extensions
    }


def evaluate(subset: str, image_dir: Path) -> dict:
    refs = pd.read_csv(ROOT / "results" / subset / "clean_match.csv")
    content_quads = {
        row.index: np.asarray(json.loads(row.content_quad), dtype=np.float32)
        for row in refs.itertuples(index=False)
        if row.valid
    }
    paths = image_paths(image_dir)
    if not paths:
        raise FileNotFoundError(f"No supported images found in {image_dir}")
    registered = set(content_quads).intersection(paths)
    if not registered:
        raise ValueError(f"No valid clean-image references match images in {image_dir}")
    accepted_all = 0
    accepted_ious = []
    corner_errors_pct = []

    for index, path in paths.items():
        image = cv2.imread(str(path))
        if image is None:
            raise OSError(f"Cannot decode image: {path}")
        page, _ = detect_page(image)
        if not page["found"]:
            continue
        accepted_all += 1
        if index not in content_quads:
            continue
        pred = np.asarray(page["corners"], dtype=np.float32)
        iou, _ = overlap(pred, content_quads[index])
        err = corner_errors(pred, content_quads[index]).mean()
        err /= np.hypot(*image.shape[:2])
        accepted_ious.append(iou)
        corner_errors_pct.append(float(err * 100))

    accepted_refs = len(accepted_ious)
    correct = sum(iou >= 0.9 for iou in accepted_ious)
    wrong = sum(iou < 0.8 for iou in accepted_ious)
    return {
        "photos": len(paths),
        "accepted_all": accepted_all,
        "registered": len(registered),
        "accepted_registered": accepted_refs,
        "correct_iou_90": correct,
        "wrong_iou_80": wrong,
        "median_corner_error_pct_diagonal": (
            float(np.median(corner_errors_pct)) if corner_errors_pct else None
        ),
        "median_iou": float(np.median(accepted_ious)) if accepted_ious else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--subset", choices=("dev", "main"), required=True)
    parser.add_argument("--image-dir", type=Path, required=True)
    args = parser.parse_args()
    result = evaluate(args.subset, args.image_dir)
    print(f"Photos: {result['photos']}")
    print(
        f"Accepted: {result['accepted_all']}/{result['photos']} "
        f"({100 * result['accepted_all'] / result['photos']:.1f}%)"
    )
    print(
        f"Registered references: {result['registered']}; "
        f"accepted: {result['accepted_registered']}"
    )
    print(
        f"Correct (IoU >= 0.9): {result['correct_iou_90']}/"
        f"{result['registered']} "
        f"({100 * result['correct_iou_90'] / result['registered']:.1f}%)"
    )
    print(
        f"Wrong (IoU < 0.8) among accepted references: "
        f"{result['wrong_iou_80']}/{result['accepted_registered']}"
        + (
            f" ({100 * result['wrong_iou_80'] / result['accepted_registered']:.1f}%)"
            if result["accepted_registered"]
            else " (no accepted references)"
        )
    )
    median_error = result["median_corner_error_pct_diagonal"]
    median_iou = result["median_iou"]
    print(
        "Median corner error (% image diagonal): "
        f"{median_error:.2f}" if median_error is not None
        else "Median corner error: no accepted references"
    )
    print(
        f"Median IoU among accepted references: {median_iou:.3f}"
        if median_iou is not None
        else "Median IoU: no accepted references"
    )


if __name__ == "__main__":
    main()
