"""Run inference on local WildDoc photos before joining the registration labels."""

import argparse
import csv
import hashlib
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess import apply_pipeline  # noqa: E402
from scripts.eval_corners import corner_errors, overlap  # noqa: E402


def predict(path, with_ocr):
    cv2.setNumThreads(1)
    im = cv2.imread(str(path))
    if im is None:
        raise OSError(path)
    rgb = im[:, :, ::-1].copy()
    _, info = apply_pipeline(rgb, "rectify+orient")
    page = info["rectify"]["page"]
    turn = info["orient"]["orientation"]
    if with_ocr:
        if not turn["confident"] or turn["probability"] < 0.90:
            _, checked = apply_pipeline(rgb, "rectify+orient_ai")
            backup = checked["orient_ai"]["orientation"]
        else:
            backup = turn
        turn.update(ocr_turn=backup["clockwise"], backup=backup.get("fallback", "unused"))
    return dict(
        index=path.stem,
        diagonal=np.hypot(*im.shape[:2]),
        method=page.get("method", page["reason"]),
        corners=json.dumps(page.get("corners", [])),
        **turn,
    )


def balanced_sample(labels):
    """Take one registered photo per group, 50 per benchmark, independent of predictions."""
    selected = {}
    for bench in ("ChartQA", "TableVQA"):
        groups = {}
        for r in sorted(labels, key=lambda r: hashlib.sha256(r["index"].encode()).digest()):
            if r["bench"] == bench and r["valid"] == "True":
                groups.setdefault(r["group"], r)
                if len(groups) == 50:
                    break
        if len(groups) != 50:
            raise ValueError(f"Insufficient registered groups for {bench}")
        selected.update(groups)
    return list(selected.values())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("subset", choices=["dev", "main"])
    parser.add_argument("images", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument("--with-ocr", action="store_true")
    parser.add_argument("--resume", action="store_true", help="Continue a partial run of the same version")
    parser.add_argument("--sample100", action="store_true")
    args = parser.parse_args()
    with (ROOT / "results" / args.subset / "clean_match.csv").open() as f:
        labels = list(csv.DictReader(f))
    if args.sample100:
        labels = balanced_sample(labels)
    paths = [args.images / (r["index"] + ".jpg") for r in labels]
    done = 0
    if args.resume and args.output.exists():
        with args.output.open() as f:
            for done, row in enumerate(csv.DictReader(f), 1):
                path = paths[done - 1]
                if (
                    path.stem != row["index"]
                    or ("ocr_turn" in row) != args.with_ocr
                    or hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]
                    or row["error_pct"] is None
                ):
                    raise ValueError(f"Resume mismatch on row {done}")
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("a" if done else "w") as f:
        # Identical JPEG captures share one prediction, including optional OCR.
        jobs = {}
        hashes = []
        for path in paths[done:]:
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes.append(digest)
            if digest not in jobs:
                jobs[digest] = pool.submit(predict, path, args.with_ocr)
        for i, (r, digest) in enumerate(zip(labels[done:], hashes)):
            p = dict(jobs[digest].result(), index=r["index"], sha256=digest)
            p.update(need="", iou="", coverage="", error_pct="")
            if r["valid"] == "True":
                p["need"] = int(float(r["rotation_cw"])) % 360
                q = np.array(json.loads(p["corners"]))
                if len(q):
                    gt = np.array(json.loads(r["content_quad"]))
                    p["iou"], p["coverage"] = overlap(q, gt)
                    p["error_pct"] = corner_errors(q, gt).mean() * 100 / p["diagonal"]
            if not i:
                writer = csv.DictWriter(f, fieldnames=p.keys(), lineterminator="\n")
                if not done:
                    writer.writeheader()
            writer.writerow(p)
            f.flush()


if __name__ == "__main__":
    main()
