"""Audit matched orientation runs and report errors by the input's original rotation."""

import csv
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1] / "results/rotation"


def read(name):
    with (ROOT / f"{name}.csv").open() as stream:
        return list(csv.DictReader(stream))


def correct(rows, field):
    return sum(r["target"] == r[field] for r in rows)


def main():
    seen = set()
    for name, size in (("dev", 400), ("main100", 100), ("fresh100", 100)):
        rows = read(name)
        if len(rows) != size or len({r["index"] for r in rows}) != size:
            raise ValueError(f"Missing or duplicate records in {name}")
        hashes = {r["sha256"] for r in rows}
        if seen.intersection(hashes):
            raise ValueError("Repeated JPEG between datasets")
        seen.update(hashes)
        labeled = [r for r in rows if r["target"]]
        unique = list({r["sha256"]: r for r in labeled}.values())
        print(name, len(rows), "registered", len(labeled), "unique registered", len(unique))
        print("All decisions", dict(Counter(r["method"] for r in rows)))
        for field in ["previous", "turn"]:
            if not all(r[field] for r in labeled):
                continue
            print(field, correct(labeled, field), "unique correct", correct(unique, field))
            for angle in [0, 90, 180, 270]:
                group = [r for r in labeled if float(r["initial"]) == angle]
                print(f"  {angle:3d} degrees {correct(group, field)}/{len(group)}")
            print("  errors", [r["index"] for r in labeled if r["target"] != r[field]])
    timing = read("timing")
    print("Paired OCR candidates", len(timing))
    for key in ("orient_ai", "orient_ensemble"):
        seconds = [float(r[key]) for r in timing]
        print(key, "mean", round(mean(seconds), 3), "median", round(median(seconds), 3))


if __name__ == "__main__":
    main()
