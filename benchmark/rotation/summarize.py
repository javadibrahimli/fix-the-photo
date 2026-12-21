"""Validate the benchmark grid and count output accuracy including abstentions."""

import csv
from pathlib import Path

root = Path(__file__).resolve().parent
results = {}
baseline = {}
with (root / "handwriting-3.3.0.csv").open() as stream:
    for row in csv.DictReader(stream):
        if row["split"] != "evaluation":
            continue
        key = int(row["page"]), int(row["input"])
        assert key not in results
        results[key] = int(row["handwriting_rotation"])
        baseline[key] = int(row["baseline_rotation"])
with (root / "sideways-3.3.0.csv").open() as stream:
    for row in csv.DictReader(stream):
        key = int(row["page"]), int(row["required"])
        assert key not in results
        results[key] = -1 if row["decision"] == "None" else int(row["decision"])

pages = range(32, 172)
angles = (0, 90, 180, 270)
assert set(results) == {(p, a) for p in pages for a in angles}
assert set(baseline) == {(p, a) for p in pages for a in (0, 180)}
assert set(results.values()) <= {-1, *angles}
for angle in angles:
    votes = [results[p, angle] for p in pages]
    correct = sum(max(0, vote) == angle for vote in votes)
    print(f"{angle:3}°  correct {correct}/140  abstained {votes.count(-1)}")
print(
    "Matched old / new:",
    sum(v == a for (_, a), v in baseline.items()),
    sum(max(0, results[p, a]) == a for p, a in baseline),
)
print(
    "All angles:",
    sum(max(0, v) == a for (_, a), v in results.items()),
    "/",
    len(results),
)
