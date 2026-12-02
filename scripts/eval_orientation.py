"""Measure the classical orientation correction against known rotations.

    python scripts/eval_orientation.py --subset dev                  # clean images, turned
    python scripts/eval_orientation.py --subset dev --photos rectify  # real photos

Clean mode: every clean (upright) image of the subset is rotated by 0, 90, 180
and 270 degrees clockwise; `classical_orientation` must return the inverse turn.
Photo mode: the real photos, after the given pipeline (e.g. "rectify" or
"identity"), against the rotation found by scripts/match_clean.py (valid
registrations only). Reported: correct, wrong (the harmful case) and abstained
(left unrotated), plus a sweep of the direction threshold, so the threshold can
be chosen on the development subset and then frozen.
"""
import argparse
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.data import SUBSET_DIR, clean_image_path, image_path  # noqa: E402
from bbl.preprocess import apply_pipeline, scan  # noqa: E402

TURNS = [0, 90, 180, 270]


def evaluate(subset: str, limit: int | None = None) -> pd.DataFrame:
    rows = pd.read_csv(SUBSET_DIR / f"{subset}.csv").drop_duplicates("group")
    if limit:
        rows = rows.head(limit)
    out = []
    for r in rows.itertuples(index=False):
        upright = cv2.imread(str(clean_image_path(r.group)), cv2.IMREAD_COLOR)
        for turn in TURNS:
            image, _ = scan.quarter_turn(upright, turn)
            o = scan.classical_orientation(image)
            out.append(dict(
                group=r.group, bench=r.bench, subset=r.subset, turn=turn,
                vertical_axis=o["vertical_axis"], score=o["direction"]["score"],
                used=o["direction"]["used"], predicted=o["clockwise"], resolved=o["resolved"], cue=o["cue"],
                axis_right=o["vertical_axis"] == (turn in (90, 270)),
            ))
    return pd.DataFrame(out)


def evaluate_photos(subset: str, pipeline: str) -> pd.DataFrame:
    from PIL import Image

    match = pd.read_csv(ROOT / "results" / subset / "clean_match.csv")
    out = []
    for r in match[match.valid].itertuples(index=False):
        rgb = np.asarray(Image.open(image_path(r.index)).convert("RGB"))
        prepared, _ = apply_pipeline(rgb, pipeline)
        o = scan.classical_orientation(cv2.cvtColor(prepared, cv2.COLOR_RGB2BGR))
        # turn = rotation that was applied to an upright page, so that turn + fix = 0 (mod 360)
        out.append(dict(
            index=r.index, bench=r.bench, subset=r.subset, turn=(360 - int(r.rotation_cw)) % 360,
            vertical_axis=o["vertical_axis"], score=o["direction"]["score"], used=o["direction"]["used"],
            predicted=o["clockwise"], resolved=o["resolved"], cue=o["cue"],
            axis_right=o["vertical_axis"] == (int(r.rotation_cw) in (90, 270)),
        ))
    return pd.DataFrame(out)


def outcome(df: pd.DataFrame, threshold: float) -> pd.Series:
    """correct / wrong / abstain for a given direction threshold (re-decided from the scores)."""
    decided = (df.score.abs() >= threshold) & (df.used >= scan.DIRECTION_MIN_CHARS)
    base = np.where(df.vertical_axis, 90, 0)
    predicted = np.where(df.score > 0, base, (base + 180) % 360)
    right = (predicted + df.turn) % 360 == 0
    return pd.Series(np.where(~decided, "abstain", np.where(right, "correct", "wrong")), index=df.index)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="dev")
    ap.add_argument("--limit", type=int, default=None, help="first N question groups only")
    ap.add_argument("--photos", metavar="PIPELINE", default=None,
                    help="evaluate real photos after this pipeline instead of turned clean images")
    args = ap.parse_args()
    if args.photos:
        df = evaluate_photos(args.subset, args.photos)
        out = ROOT / "results" / args.subset / f"orientation_photos_{args.photos.replace('+', '_')}.csv"
    else:
        df = evaluate(args.subset, args.limit)
        out = ROOT / "results" / args.subset / "orientation_clean.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False, lineterminator="\n")

    right = (df.predicted + df.turn) % 360 == 0
    df["outcome"] = np.where(~df.resolved, "abstain", np.where(right, "correct", "wrong"))
    df["rotated"] = np.where(df.turn == 0, "upright", "rotated")
    print("all cues: share of images (%)")
    table = pd.crosstab([df.bench, df.turn], df.outcome, normalize="index").mul(100).round(1)
    print(table.to_string())
    print(pd.crosstab(df.rotated, df.outcome, normalize="index").mul(100).round(1).to_string())
    print("\noverall:", df.outcome.value_counts(normalize=True).mul(100).round(1).to_dict(), "n", len(df))
    print("decided by:", df.cue.value_counts(dropna=False).to_dict())
    print("text axis right:", round(df.axis_right.mean() * 100, 1), "%")
    print(f"\nglyph cue alone, threshold sweep (overall %, {scan.DIRECTION_MIN_SCORE} is used):")
    for t in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30]:
        print(f"  {t:.2f}", outcome(df, t).value_counts(normalize=True).mul(100).round(1).to_dict())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
