"""Run the frozen VLM on a subset with a given preprocessing pipeline, then score it.

    python scripts/run_eval.py --subset main --pipeline identity
    python scripts/run_eval.py --subset main --pipeline raw --limit 40   # smoke test

"raw" feeds the decoded photo straight to the model (no numpy round trip);
"identity" goes through the preprocessing path and must give identical answers.
--source clean evaluates the original (scanned / born-digital) image once per
question instead of the 4 photos: the clean upper bound.
Predictions are appended to results/<subset>/<pipeline>/predictions.jsonl, so an
interrupted run resumes where it stopped.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.data import SUBSET_DIR, clean_image_path, image_path  # noqa: E402
from bbl.preprocess import apply_pipeline  # noqa: E402
from bbl.prompts import build_prompt  # noqa: E402
from bbl.scoring import score_rows, summarize  # noqa: E402
from bbl import vlm  # noqa: E402


def git_state() -> dict:
    """Commit hash and dirty flag, so every result can be traced to the code that produced it."""
    import subprocess
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "bbl", "scripts", "configs"],
                                    cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return {"git_commit": rev or None, "git_dirty": dirty}
    except OSError:
        return {"git_commit": None, "git_dirty": None}


def past_stop_time(stop_at, started):
    """True once local time passes HH:MM (a stop time earlier than the start means next day)."""
    if not stop_at:
        return False
    from datetime import datetime, timedelta
    start = datetime.fromtimestamp(started)
    h, m = map(int, stop_at.split(":"))
    stop = start.replace(hour=h, minute=m, second=0, microsecond=0)
    if stop <= start:
        stop += timedelta(days=1)
    return datetime.now() >= stop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="main")
    ap.add_argument("--pipeline", default="raw")
    ap.add_argument("--limit", type=int, default=None, help="first N question groups only")
    ap.add_argument("--max-pixels", type=int, default=vlm.PROJECT_MAX_PIXELS)
    ap.add_argument("--source", choices=["wild", "clean"], default="wild")
    ap.add_argument("--stop-at", default=None,
                    help="HH:MM local time; stop cleanly after the current image (resume later)")
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    args = ap.parse_args()

    rows = pd.read_csv(SUBSET_DIR / f"{args.subset}.csv", dtype={"answer": str, "qid": str})
    if args.limit:
        rows = rows[rows["group"].isin(rows["group"].drop_duplicates().head(args.limit))]
    if args.source == "clean":
        rows = rows[rows["capture"] == 1]
    run_name = ("clean_" if args.source == "clean" else "") + args.pipeline + args.tag
    out_dir = ROOT / "results" / args.subset / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / "predictions.jsonl"
    done = set()
    if pred_file.exists():
        done = {json.loads(l)["index"] for l in pred_file.read_text(encoding="utf8").splitlines() if l}
    (out_dir / "config.json").write_text(json.dumps(
        {**vars(args), "model": vlm.MODEL_ID, "min_pixels": vlm.MIN_PIXELS, **git_state()}, indent=2))

    todo = rows[~rows["index"].isin(done)]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to run -> {out_dir}")
    if len(todo):
        model = vlm.QwenVL(max_pixels=args.max_pixels)
        t0 = time.time()
        with pred_file.open("a", encoding="utf8") as f:
            for k, r in enumerate(todo.itertuples(index=False), 1):
                if past_stop_time(args.stop_at, t0):
                    print(f"stop time {args.stop_at} reached after {k - 1} images; rerun to resume")
                    return
                src = clean_image_path(r.group) if args.source == "clean" else image_path(r.index)
                img = Image.open(src).convert("RGB")
                info = {}
                if args.pipeline != "raw":
                    arr, info = apply_pipeline(np.asarray(img), args.pipeline)
                    img = Image.fromarray(arr)
                torch.cuda.reset_peak_memory_stats()
                t = time.time()
                pred = model.answer(img, build_prompt(r.index, r.question))
                rec = {"index": r.index, "prediction": pred, "seconds": round(time.time() - t, 3),
                       "peak_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       "size": list(img.size), "info": info}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                f.flush()
                if k % 25 == 0 or k == len(todo):
                    el = time.time() - t0
                    print(f"  {k}/{len(todo)}  {el / k:.2f}s/img  eta {el / k * (len(todo) - k) / 60:.0f} min",
                          flush=True)

    preds = pd.read_json(pred_file, lines=True, dtype={"prediction": str})
    merged = rows.merge(preds[["index", "prediction"]], on="index", how="inner")
    scored = score_rows(merged)
    scored.drop(columns=["shard"]).to_csv(out_dir / "scored.csv", index=False)
    summary = summarize(scored)
    summary.to_csv(out_dir / "summary.csv", index=False)
    print(summary.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
