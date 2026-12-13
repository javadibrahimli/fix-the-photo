"""Score upright output after rectification and time only the orientation stage."""

import argparse
import csv
import hashlib
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess import apply_pipeline  # noqa: E402
from bbl.preprocess.orientation.document import MODEL, _session  # noqa: E402
from bbl.preprocess.orientation.fusion import orient_rgb  # noqa: E402
from scripts.measure_geometry import balanced_sample  # noqa: E402
from scripts.summarize_geometry import need_after_rectify, read  # noqa: E402


def predict(path):
    cv2.setNumThreads(1)
    _session(MODEL)
    image = cv2.imread(str(path))
    if image is None:
        raise OSError(path)
    page, meta = apply_pipeline(image[:, :, ::-1].copy(), "rectify")
    record = meta["rectify"]["page"]
    start = time.perf_counter()
    info = {}
    orient_rgb(page, info, page_found=record["found"], ai_fallback=True, ensemble=True)
    elapsed = time.perf_counter() - start
    r = info["orientation"]
    return dict(
        corners=json.dumps(record.get("corners", [])),
        turn=r["clockwise"],
        method=r.get("fallback", "classical"),
        seconds=round(elapsed, 5),
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("subset", choices=["dev", "main100", "group100", "fresh100"])
    ap.add_argument("images", type=Path)
    ap.add_argument("output", type=Path)
    ap.add_argument("--workers", type=int, default=3)
    args = ap.parse_args()
    source = "dev" if args.subset == "dev" else "main"
    labels = read(ROOT / "results" / source / "clean_match.csv")
    if source == "main":
        first = balanced_sample(labels)
        exclude = {r["group"] for r in first}
        remaining = [r for r in labels if r["group"] not in exclude]
        labels = first if args.subset == "main100" else balanced_sample(remaining)
        if args.subset == "fresh100":
            seen = {
                r["sha256"] for name in ("dev", "main100") for r in read(ROOT / "results/rotation" / f"{name}.csv")
            }
            selected = {r["group"] for r in labels}
            # Preserve the original selection except for identical JPEGs.
            keep = []
            for r in labels:
                digest = hashlib.sha256((args.images / (r["index"] + ".jpg")).read_bytes()).hexdigest()
                if digest not in seen:
                    keep.append(r)
                    seen.add(digest)
            for r in sorted(remaining, key=lambda x: hashlib.sha256(x["index"].encode()).digest()):
                if len(keep) == 100:
                    break
                if (
                    r["valid"] != "True"
                    or r["group"] in selected
                    or sum(k["bench"] == r["bench"] for k in keep) >= 50
                ):
                    continue
                digest = hashlib.sha256((args.images / (r["index"] + ".jpg")).read_bytes()).hexdigest()
                if digest not in seen:
                    keep.append(r)
                    seen.add(digest)
                    selected.add(r["group"])
            if len(keep) != 100:
                raise ValueError("Insufficient distinct registered JPEGs")
            labels = keep
    cache = {}
    original = ROOT / "results/rotation/group100.csv"
    if args.subset == "fresh100" and original.exists():
        cache = {r["sha256"]: r for r in read(original)}
    history = ROOT / "results/geometry" / f"{args.subset}-final.csv"
    prior = {r["index"]: r for r in read(history)} if history.exists() else {}
    with ProcessPoolExecutor(args.workers) as pool, args.output.open("w") as out:
        jobs = {}
        hashes = []
        for r in labels:
            path = args.images / (r["index"] + ".jpg")
            digest = hashlib.sha256(path.read_bytes()).hexdigest()
            hashes.append(digest)
            if digest not in jobs and digest not in cache:
                jobs[digest] = pool.submit(predict, path)
        for i, (ref, digest) in enumerate(zip(labels, hashes)):
            if digest in cache:
                row = dict(cache[digest], index=ref["index"])
            else:
                row = dict(index=ref["index"], sha256=digest, **jobs[digest].result())
            corners = json.loads(row["corners"])
            row["target"] = need_after_rectify(corners, ref) if ref["valid"] == "True" else ""
            row["initial"] = ref["rotation_cw"] if ref["valid"] == "True" else ""
            row["previous"] = ""
            if prior:
                old = prior[row["index"]]
                if old["sha256"] != digest or old["corners"] != row["corners"]:
                    raise ValueError(f"Input or rectification changed for {row['index']}")
                row["previous"] = old["ocr_turn"]
            if i == 0:
                writer = csv.DictWriter(out, fieldnames=row.keys(), lineterminator="\n")
                writer.writeheader()
            writer.writerow(row)
            out.flush()


if __name__ == "__main__":
    main()
