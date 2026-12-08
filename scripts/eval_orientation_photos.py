import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

METHODS = {"rules": "rectify+orient_rules", "fusion": "rectify+orient"}


def predict(index: str) -> dict:
    from PIL import Image

    from bbl.data import image_path
    from bbl.preprocess import apply_pipeline

    rgb = np.asarray(Image.open(image_path(index)).convert("RGB"))
    out = {"index": index}
    for name, pipeline in METHODS.items():
        _, info = apply_pipeline(rgb, pipeline)
        step = info.get(pipeline.split("+")[-1], {})
        out[name] = int(step.get("orientation", {}).get("clockwise", 0))
        out["page_found"] = bool(info.get("rectify", {}).get("page", {}).get("found", False))
    return out


def outcome(need: pd.Series, fix: pd.Series) -> dict:
    rotated, right = need != 0, fix == need
    harmed = ~rotated & (fix != 0)
    return {"photos": len(need), "final upright %": round(((~rotated & ~harmed) | (rotated & right)).mean() * 100, 1),
            "rotated fixed %": round(right[rotated].mean() * 100, 1), "upright harmed": int(harmed.sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="main")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    match = pd.read_csv(ROOT / "results" / args.subset / "clean_match.csv")
    match = match[match.valid]
    if args.limit:
        match = match.sample(args.limit, random_state=0)
    with ProcessPoolExecutor(args.workers) as ex:
        pred = pd.DataFrame(list(ex.map(predict, match["index"], chunksize=4)))
    d = match[["index", "bench"]].assign(need=match.rotation_cw.astype(int) % 360).merge(pred, on="index")
    out = ROOT / "results" / args.subset / "orientation_photos.csv"
    d.to_csv(out, index=False, lineterminator="\n")
    rows = [{"method": m, "bench": b, **outcome(g.need, g[m])} for m in METHODS for b, g in [("all", d), *d.groupby("bench")]]
    print(pd.DataFrame(rows).to_string(index=False))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
