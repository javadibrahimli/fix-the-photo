import argparse
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess.orientation.fusion import MODEL, TURN_THRESHOLD  # noqa: E402

TURNS = (0, 90, 180, 270)


def page_rows(row: tuple[str, int]) -> list[dict]:
    from PIL import Image

    from bbl.data import image_path
    from bbl.preprocess import apply_pipeline
    from bbl.preprocess.imaging import quarter_turn
    from bbl.preprocess.orientation import fusion

    index, rotation = row
    rectified, info = apply_pipeline(np.asarray(Image.open(image_path(index)).convert("RGB")), "rectify")
    upright = quarter_turn(cv2.cvtColor(rectified, cv2.COLOR_RGB2BGR), rotation)[0]
    found = info["rectify"]["page"]["found"]
    out = []
    for k in TURNS:
        e = fusion.orientation_evidence(quarter_turn(upright, k)[0], found)
        out.append(dict(index=index, k=k, natural=k == (360 - rotation) % 360, axis=fusion.axis_features(e),
                        upright=fusion.direction_features(e, False), sideways=fusion.direction_features(e, True)))
    return out


def fit(rows: pd.DataFrame):
    from sklearn.linear_model import LogisticRegression

    axis = LogisticRegression(C=1.0, max_iter=3000).fit(np.stack(rows.axis), rows.k.isin([90, 270]))
    level, side = rows[rows.k.isin([0, 180])], rows[rows.k.isin([90, 270])]
    x = np.vstack([np.stack(level.upright), np.stack(side.sideways)])
    y = np.r_[level.k == 0, side.k == 270]
    direction = LogisticRegression(C=1.0, max_iter=3000).fit(x, y)
    return axis, direction


def decide(axis, direction, rows: pd.DataFrame) -> np.ndarray:
    pv = axis.predict_proba(np.stack(rows.axis))[:, 1]
    pu = direction.predict_proba(np.stack(rows.upright))[:, 1]
    ps = direction.predict_proba(np.stack(rows.sideways))[:, 1]
    probs = np.stack([(1 - pv) * pu, pv * ps, (1 - pv) * (1 - pu), pv * (1 - ps)], axis=1)
    best = probs.argmax(axis=1)
    return np.where(probs.max(axis=1) >= TURN_THRESHOLD, 90 * best, 0)


def main():
    from sklearn.model_selection import GroupKFold

    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="dev")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", type=Path, default=MODEL)
    args = ap.parse_args()
    match = pd.read_csv(ROOT / "results" / args.subset / "clean_match.csv")
    match = match[match.valid]
    with ProcessPoolExecutor(args.workers) as ex:
        rows = pd.DataFrame([r for page in ex.map(page_rows, zip(match["index"], match.rotation_cw.astype(int)))
                             for r in page])
    rows["group"] = rows["index"].str.replace(r"-\d+-(\w+)$", r"-\1", regex=True)
    fix = np.zeros(len(rows), int)
    for train, test in GroupKFold(5).split(rows, groups=rows.group):
        fix[test] = decide(*fit(rows.iloc[train]), rows.iloc[test])
    print(f"{len(match)} registered photos, 5-fold cross-validation by question")
    for name, part in (("as photographed", rows.natural), ("all four turns", rows.k >= 0)):
        k, f = rows.k[part], fix[part]
        rotated, right = k != 0, (f + k) % 360 == 0
        harmed = ~rotated & (f != 0)
        print(f"  {name:16s} n {part.sum():5d}  final upright {((~rotated & ~harmed) | (rotated & right)).mean() * 100:.1f}%"
              f"  rotated fixed {right[rotated].mean() * 100:.1f}%  upright harmed {harmed.sum()}")
    axis, direction = fit(rows)
    np.savez(args.output, axis_coef=axis.coef_[0], axis_intercept=axis.intercept_,
             dir_coef=direction.coef_[0], dir_intercept=direction.intercept_)
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
