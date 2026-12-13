"""Paired wall time for ambiguous inputs that previously triggered OCR."""

import argparse
import csv
import sys
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess import apply_pipeline  # noqa: E402
from bbl.preprocess.orientation.document import MODEL, _session  # noqa: E402
from bbl.preprocess.orientation.fusion import orient_rgb  # noqa: E402
from scripts.summarize_geometry import read  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", type=Path)
    parser.add_argument("--count", type=int, default=12)
    args = parser.parse_args()
    cv2.setNumThreads(1)
    _session(MODEL)
    rows = read(ROOT / "results/geometry/dev-final.csv")
    selected = {r["sha256"]: r for r in rows if r["backup"] != "unused" and r["need"]}
    writer = csv.DictWriter(
        sys.stdout,
        fieldnames=["index", "orient_ai", "orient_ensemble", "old_turn", "new_turn"],
        lineterminator="\n",
    )
    writer.writeheader()
    for i, digest in enumerate(sorted(selected)[: args.count]):
        name = selected[digest]["index"]
        bgr = cv2.imread(str(args.images / (name + ".jpg")))
        page, log = apply_pipeline(bgr[:, :, ::-1].copy(), "rectify")
        found = log["rectify"]["page"]["found"]
        row = dict(index=name)
        for use_model in [bool(i % 2), not bool(i % 2)]:
            info = {}
            start = time.perf_counter()
            orient_rgb(page, info, page_found=found, ai_fallback=True, ensemble=use_model)
            row["orient_ensemble" if use_model else "orient_ai"] = round(time.perf_counter() - start, 4)
            row["new_turn" if use_model else "old_turn"] = info["orientation"]["clockwise"]
        writer.writerow(row)
        sys.stdout.flush()


if __name__ == "__main__":
    main()
