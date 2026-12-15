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
C = 3.0


def page_rows(row: tuple[str, int]) -> list[dict]:
    from PIL import Image

    from bbl.data import image_path
    from bbl.preprocess import apply_pipeline
    from bbl.preprocess.imaging import quarter_turn
    from bbl.preprocess.orientation import fusion
    from bbl.preprocess.orientation.evidence import paper_background

    cv2.setNumThreads(1)
    index, need = row
    rectified, info = apply_pipeline(np.asarray(Image.open(image_path(index)).convert("RGB")), "rectify")
    page = info["rectify"]["page"]
    found = bool(page["found"])
    paper = found and page.get("method") != "screen_window"
    photo = cv2.cvtColor(rectified, cv2.COLOR_RGB2BGR)
    out = []
    # the evidence the system sees at run time, paper filter included; every photo is also turned by 90, 180, 270
    with paper_background(fusion.PAPER_BACKGROUND if paper else 0.0):
        for j in TURNS:
            e = fusion.orientation_evidence(quarter_turn(photo, j)[0] if j else photo, found)
            out.append(dict(index=index, turn=(need - j) % 360, natural=j == 0, axis=fusion.axis_features(e),
                            upright=fusion.direction_features(e, False), sideways=fusion.direction_features(e, True)))
    return out


def fit(rows: pd.DataFrame):
    from sklearn.linear_model import LogisticRegression

    vertical = rows.turn.isin([90, 270]).to_numpy()
    axis = LogisticRegression(C=C, max_iter=5000).fit(np.stack(rows.axis), vertical)
    x = np.stack([s if v else u for u, s, v in zip(rows.upright, rows.sideways, vertical)])
    direction = LogisticRegression(C=C, max_iter=5000).fit(x, rows.turn.isin([0, 90]).to_numpy())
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
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--output", type=Path, default=MODEL)
    args = ap.parse_args()
    # registered photos, and unregistered ones labelled by scripts/angle_labels.py
    labels = pd.read_csv(ROOT / "results" / args.subset / "orientation_labels.csv")
    with ProcessPoolExecutor(args.workers) as ex:
        rows = pd.DataFrame([r for page in ex.map(page_rows, zip(labels["index"], labels.need.astype(int)), chunksize=2)
                             for r in page])
    rows["group"] = rows["index"].str.replace(r"-\d+-(\w+)$", r"-\1", regex=True)
    fix = np.zeros(len(rows), int)
    for train, test in GroupKFold(5).split(rows, groups=rows.group):
        fix[test] = decide(*fit(rows.iloc[train]), rows.iloc[test])
    print(f"{len(labels)} labelled photos ({(labels.source == 'registered').sum()} registered), "
          f"5-fold cross-validation by question, without the second view")
    for name, part in (("as photographed", rows.natural), ("all four turns", rows.turn >= 0)):
        turn, f = rows.turn[part], fix[part]
        harmed = (turn == 0) & (f != 0)
        print(f"  {name:16s} n {part.sum():5d}  upright {(f == turn).mean() * 100:.1f}%  upright photos turned {harmed.sum()}")
    axis, direction = fit(rows)
    np.savez(args.output, axis_coef=axis.coef_[0], axis_intercept=axis.intercept_,
             dir_coef=direction.coef_[0], dir_intercept=direction.intercept_)
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
