import json
import subprocess
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd

from .scoring import score_rows, summarize

ROOT = Path(__file__).resolve().parents[1]


def git_state() -> dict:
    try:
        rev = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "bbl", "scripts", "configs"],
                                    cwd=ROOT, capture_output=True, text=True).stdout.strip())
        return {"git_commit": rev or None, "git_dirty": dirty}
    except OSError:
        return {"git_commit": None, "git_dirty": None}


def record_config(path: Path, config: dict) -> None:
    state = git_state()
    if path.exists():
        cfg = json.loads(path.read_text())
        if state["git_commit"] != cfg.get("git_commit") or state["git_dirty"]:
            cfg.setdefault("resumed_with", []).append(state)
    else:
        cfg = {**config, **state}
    path.write_text(json.dumps(cfg, indent=2))


def write_scores(rows: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    preds = pd.read_json(out_dir / "predictions.jsonl", lines=True, dtype={"prediction": str})
    merged = rows.merge(preds[["index", "prediction"]], on="index", how="inner")
    scored = score_rows(merged)
    scored.drop(columns=["shard"], errors="ignore").to_csv(
        out_dir / "scored.csv", index=False, lineterminator="\n")
    summary = summarize(scored)
    summary.to_csv(out_dir / "summary.csv", index=False, lineterminator="\n")
    return summary


def past_stop_time(stop_at, started) -> bool:
    if not stop_at:
        return False
    start = datetime.fromtimestamp(started)
    h, m = map(int, stop_at.split(":"))
    stop = start.replace(hour=h, minute=m, second=0, microsecond=0)
    if stop <= start:
        stop += timedelta(days=1)
    return datetime.now() >= stop
