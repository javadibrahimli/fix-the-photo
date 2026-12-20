"""Run from project root. Compare saved CSVs from separate revisions."""

import csv
import hashlib
import json
import sys
import time
from pathlib import Path
import cv2

sys.path.insert(0, ".")
from bbl.preprocess import apply_pipeline


def main():
    cv2.setNumThreads(2)
    paths = Path("benchmark/sample.txt").read_text().splitlines()
    with open(sys.argv[1], "w", buffering=1) as f:
        writer = csv.writer(f)
        writer.writerow(["index", "method", "ms", "pixels", "metadata"])
        for i, path in enumerate(paths[:1] + paths):
            image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
            for method in ("rectify", "rectify+orient", "scan"):
                start = time.perf_counter()
                result, info = apply_pipeline(image, method)
                ms = 1000 * (time.perf_counter() - start)
                if i:
                    digest = hashlib.sha256(
                        str(result.shape).encode() + result.tobytes()
                    ).hexdigest()
                    writer.writerow(
                        [
                            Path(path).stem,
                            method,
                            round(ms, 3),
                            digest,
                            json.dumps(info, sort_keys=True, default=str),
                        ]
                    )


if __name__ == "__main__":
    main()
