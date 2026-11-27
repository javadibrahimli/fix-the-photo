"""Build a fixed evaluation subset from a config and extract its photos to data/images/.

    python scripts/make_subset.py configs/subset_main.json
    python scripts/make_subset.py configs/subset_dev.json    # disjoint from main
"""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from bbl.data import SUBSET_DIR, extract_clean_images, extract_images, make_subset  # noqa: E402

if __name__ == "__main__":
    cfg_path = Path(sys.argv[1])
    cfg = json.loads(cfg_path.read_text())
    exclude = set()
    for name in cfg.get("exclude_subsets", []):
        exclude |= set(pd.read_csv(SUBSET_DIR / f"{name}.csv")["group"])
    sub = make_subset(cfg["groups_per_stratum"], seed=cfg["seed"], exclude=exclude)
    SUBSET_DIR.mkdir(parents=True, exist_ok=True)
    out = SUBSET_DIR / f"{cfg_path.stem.removeprefix('subset_')}.csv"
    sub.to_csv(out, index=False)
    print(f"{len(sub)} rows / {sub['group'].nunique()} groups -> {out}")
    print(sub.groupby(["bench", "subset"]).size().to_string())
    extract_images(sub)
    print("photos extracted")
    extract_clean_images(sub)
    print("clean source images extracted")
