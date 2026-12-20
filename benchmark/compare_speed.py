"""Compare two check_speed.py runs and fail on any output change."""

from pathlib import Path
import pandas as pd

root = Path(__file__).parent


def read(version):
    return pd.read_csv(root / f"{version}.csv").set_index(
        ["method", "index"], verify_integrity=True
    )


before, after = read("before"), read("after")
assert len(before) == 300 and before.index.equals(after.index)
pairs = before.join(after, lsuffix="_old", rsuffix="_new")
for field in ("pixels", "metadata"):
    pairs[field] = pairs[field + "_old"] == pairs[field + "_new"]
result = pairs.groupby(level="method").agg(
    count=("pixels", "size"),
    identical=("pixels", "sum"),
    decisions=("metadata", "sum"),
    old_ms=("ms_old", "median"),
    new_ms=("ms_new", "median"),
    old_p95=("ms_old", lambda x: x.quantile(0.95)),
    new_p95=("ms_new", lambda x: x.quantile(0.95)),
)
result["speedup"] = result.old_ms / result.new_ms
print(result.round(3).to_string())
result.to_csv(root / "optimization.csv", float_format="%.3f")
assert pairs[["pixels", "metadata"]].all().all()
