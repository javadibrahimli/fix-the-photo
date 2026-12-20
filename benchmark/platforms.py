"""Summarize three-repeat timings and registered content measurements."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

root = Path(__file__).parent
runs = pd.concat([pd.read_csv(root / name) for name in ("vision.csv", "rectify.csv")])
assert len(runs) == 900
assert runs.groupby(["method", "index"]).repeat.nunique().eq(3).all()
assert runs.groupby("index").size().eq(9).all()
times = runs.groupby(["method", "index"])[["ms", "found"]].median()
print(
    times.groupby(level=0).agg(
        {"ms": ["median", lambda s: s.quantile(0.95)], "found": "sum"}
    )
)
geo = pd.read_csv(root / "geometry.csv")
assert geo.groupby("index").method.nunique().eq(3).all()
print(geo.groupby("method")[["coverage", "iou"]].mean() * 100)
corners = pd.read_csv(root / "corners.csv").set_index("index")
for f in ("before.csv", "after.csv"):
    rows = pd.read_csv(root / f).query("method=='rectify'")
    for row in rows.itertuples():
        page = json.loads(row.metadata)["rectify"]["page"]
        ref = corners.loc[row.index]
        assert page["found"] == ref.found == times.loc[("rectify", row.index), "found"]
        if page["found"]:
            assert np.array_equal(
                np.array(page["corners"]).flatten(), ref.iloc[2:].values
            )
