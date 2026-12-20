"""Measure the optimized perspective step with the Apple repeat count."""

from pathlib import Path
import csv
import sys
import time

import cv2

sys.path.insert(0, ".")
from bbl.preprocess import apply_pipeline

cv2.setNumThreads(2)
paths = Path("benchmark/sample.txt").read_text().splitlines()
writer = csv.writer(sys.stdout)
writer.writerow(["index", "method", "repeat", "ms", "found"])
for i, path in enumerate(paths[:1] + paths):
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    for j in range(3 if i else 1):
        start = time.perf_counter()
        result, info = apply_pipeline(image, "rectify")
        elapsed = 1000 * (time.perf_counter() - start)
        if i:
            writer.writerow(
                [
                    Path(path).stem,
                    "rectify",
                    j,
                    round(elapsed, 3),
                    int(info["rectify"]["page"]["found"]),
                ]
            )
