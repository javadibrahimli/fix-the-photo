import argparse
import json
import sys
import time
from pathlib import Path

# On Windows torch must be loaded before pandas: once pyarrow's DLLs are loaded,
# torch's c10.dll fails to initialise (OSError WinError 1114).
import torch  # noqa: I001
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.data import SUBSET_DIR, clean_image_path, image_path  # noqa: E402
from bbl.preprocess import apply_pipeline  # noqa: E402
from bbl.prompts import build_prompt  # noqa: E402
from bbl.runs import past_stop_time, record_config, write_scores  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="main")
    ap.add_argument("--pipeline", default="raw")
    ap.add_argument("--limit", type=int, default=None, help="first N question groups only")
    ap.add_argument("--max-pixels", type=int, default=None,
                    help="default: bbl.vlm.PROJECT_MAX_PIXELS (3.2 MP)")
    ap.add_argument("--source", choices=["wild", "clean"], default="wild")
    ap.add_argument("--stop-at", default=None,
                    help="HH:MM local time; stop cleanly after the current image (resume later)")
    ap.add_argument("--tag", default="", help="suffix for the output directory")
    ap.add_argument("--image-dir", default=None, help="read <index>.png from here when present")
    ap.add_argument("--model", choices=["qwen2.5-vl-7b", "qwen3.5-9b", "internvl3.5-8b"], default="qwen2.5-vl-7b",
                    help="the other models write to <pipeline>_<model> and need transformers 5")
    args = ap.parse_args()

    rows = pd.read_csv(SUBSET_DIR / f"{args.subset}.csv", dtype={"answer": str, "qid": str})
    if args.limit:
        rows = rows[rows["group"].isin(rows["group"].drop_duplicates().head(args.limit))]
    if args.source == "clean":
        rows = rows[rows["capture"] == 1]
    run_name = (("clean_" if args.source == "clean" else "") + args.pipeline + args.tag
                + ("" if args.model == "qwen2.5-vl-7b" else "_" + args.model))
    out_dir = ROOT / "results" / args.subset / run_name
    out_dir.mkdir(parents=True, exist_ok=True)
    pred_file = out_dir / "predictions.jsonl"
    done = set()
    if pred_file.exists():
        done = {json.loads(l)["index"] for l in pred_file.read_text(encoding="utf8").splitlines() if l}
    todo = rows[~rows["index"].isin(done)]
    print(f"{len(rows)} rows, {len(done)} done, {len(todo)} to run -> {out_dir}")
    steps = args.pipeline.split("+")
    oracle = None
    if "oracle_orient" in steps:
        if steps[0] != "oracle_orient" or args.source != "wild":
            raise SystemExit("oracle_orient must be the first step and needs --source wild")
        match = pd.read_csv(ROOT / "results" / args.subset / "clean_match.csv")
        oracle = {i: int(r) for i, r, v in zip(match["index"], match["rotation_cw"], match["valid"]) if v}
        steps = steps[1:]
    if len(todo):
        from bbl import vlm
        if args.model == "qwen3.5-9b":
            record_config(out_dir / "config.json",
                          {"subset": args.subset, "pipeline": args.pipeline, "model": vlm.QWEN35_ID,
                           "longest_edge": vlm.QWEN35_LONGEST_EDGE, "enable_thinking": False,
                           "decoding": "greedy", "max_new_tokens": 128})
            model = vlm.Qwen35()
        elif args.model == "internvl3.5-8b":
            record_config(out_dir / "config.json",
                          {"subset": args.subset, "pipeline": args.pipeline, "model": vlm.INTERNVL_ID,
                           "longest_edge": vlm.INTERNVL_LONGEST_EDGE, "crop_to_patches": True,
                           "max_patches": vlm.INTERNVL_MAX_PATCHES, "decoding": "greedy", "max_new_tokens": 128})
            model = vlm.InternVL35()
        else:
            if args.max_pixels is None:
                args.max_pixels = vlm.PROJECT_MAX_PIXELS
            record_config(out_dir / "config.json",
                          {**vars(args), "model": vlm.MODEL_ID, "min_pixels": vlm.MIN_PIXELS})
            model = vlm.QwenVL(max_pixels=args.max_pixels)
        t0 = time.time()
        with pred_file.open("a", encoding="utf8") as f:
            for k, r in enumerate(todo.itertuples(index=False), 1):
                if past_stop_time(args.stop_at, t0):
                    print(f"stop time {args.stop_at} reached after {k - 1} images; rerun to resume")
                    return
                src = clean_image_path(r.group) if args.source == "clean" else image_path(r.index)
                if args.image_dir and (Path(args.image_dir) / f"{r.index}.png").exists():
                    src = Path(args.image_dir) / f"{r.index}.png"
                img = Image.open(src).convert("RGB")
                info = {}
                if args.pipeline != "raw":
                    arr = np.asarray(img)
                    if oracle is not None:
                        turn = oracle.get(r.index)
                        info["oracle_orient"] = {"clockwise": turn} if turn is not None else {"skipped": "not_registered"}
                        if turn:
                            arr = np.rot90(arr, -(turn // 90)).copy()
                    if steps:
                        arr, more = apply_pipeline(arr, "+".join(steps))
                        info.update(more)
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

    print(write_scores(rows, out_dir).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
