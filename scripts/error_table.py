import argparse
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.corrections import load_corrections, question_of  # noqa: E402
from bbl.data import SUBSET_DIR  # noqa: E402

CLASSICAL, AI = "rectify+orient", "rectify_ai+orient_ensemble"
METRIC = "score_format_robust"


def load(subset: str, run: str, key: str = "index") -> tuple[pd.DataFrame, dict]:
    base = ROOT / "results" / subset / run
    scored = pd.read_csv(base / "scored.csv", dtype=str, keep_default_na=False).set_index(key)
    info = {}
    for line in open(base / "predictions.jsonl", encoding="utf8"):
        r = json.loads(line)
        info[r["index"]] = r.get("info", {})
    return scored, info


def step(info: dict, prefix: str) -> dict:
    return next((v for k, v in info.items() if k.startswith(prefix)), {})


def cause(row, fixes: dict) -> str:
    fix = fixes.get(row["index"]) or fixes.get(question_of(row["index"]))
    if fix:
        return f"benchmark error: {fix}"
    if not row.registered:
        return "not registered to the digital image (cause not checkable)"
    if not row.upright_classical:
        return "not upright after correction"
    if not row.page_found:
        return "upright, no page found"
    return "page and orientation right, model wrong"


def build(subset: str) -> pd.DataFrame:
    rows = pd.read_csv(SUBSET_DIR / f"{subset}.csv", dtype=str, keep_default_na=False).set_index("index")
    raw, _ = load(subset, "raw")
    clean, _ = load(subset, "clean_raw", key="group")
    classical, info_c = load(subset, CLASSICAL)
    ai, info_ai = load(subset, AI)
    match = pd.read_csv(ROOT / "results" / subset / "clean_match.csv").set_index("index")
    out = []
    for i in rows.index:
        page = step(info_c[i], "rectify").get("page", {})
        turn = int(step(info_c[i], "orient").get("orientation", {}).get("clockwise", 0))
        turn_ai = int(step(info_ai[i], "orient").get("orientation", {}).get("clockwise", 0))
        registered = i in match.index and bool(match.loc[i, "valid"])
        need = int(match.loc[i, "rotation_cw"]) % 360 if registered else None
        out.append(dict(
            index=i, bench=rows.loc[i, "bench"], subset=rows.loc[i, "subset"], question=rows.loc[i, "question"], answer=rows.loc[i, "answer"],
            right_digital=float(clean.loc[rows.loc[i, "group"], METRIC]) == 1, right_raw=float(raw.loc[i, METRIC]) == 1,
            right_classical=float(classical.loc[i, METRIC]) == 1, right_ai=float(ai.loc[i, METRIC]) == 1,
            prediction_classical=classical.loc[i, "prediction"], prediction_ai=ai.loc[i, "prediction"],
            page_found=bool(page.get("found")), page_reason=page.get("reason", ""),
            page_found_ai=bool(step(info_ai[i], "rectify").get("page", {}).get("found")),
            registered=registered, turn_needed=need, turn_classical=turn, turn_ai=turn_ai,
            upright_classical=None if need is None else turn == need, upright_ai=None if need is None else turn_ai == need,
        ))
    d = pd.DataFrame(out)
    d = d[~d.right_classical | ~d.right_ai].copy()
    d["harmed"] = d.right_raw & ~d.right_classical
    c = load_corrections()
    fixes = {r.target: r.kind.replace("_", " ") for r in c.itertuples()}
    d["cause"] = d.apply(cause, axis=1, fixes=fixes)
    return d.sort_values(["cause", "bench", "index"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="main")
    args = ap.parse_args()
    d = build(args.subset)
    out = ROOT / "results" / args.subset / "errors.csv"
    d.to_csv(out, index=False, lineterminator="\n")
    print(f"{len(d)} photos wrong with the classical or the AI-backup setup")
    print(d.groupby("cause").agg(photos=("index", "size"), right_on_digital=("right_digital", "sum"),
                                 fixed_by_ai=("right_ai", "sum")).to_string())
    print(f"-> {out}")


if __name__ == "__main__":
    main()
