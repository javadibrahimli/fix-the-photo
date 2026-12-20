import sys, cv2, csv
from pathlib import Path

sys.path.insert(0, ".")
from bbl.preprocess import apply_pipeline

cv2.setNumThreads(2)
with open("benchmark/corners.csv", "w") as f:
    w = csv.writer(f)
    w.writerow(
        ["index", "method", "found"] + [a + str(i) for i in range(1, 5) for a in "xy"]
    )
    for s in Path("benchmark/sample.txt").read_text().splitlines():
        a = cv2.cvtColor(cv2.imread(s), cv2.COLOR_BGR2RGB)
        page = apply_pipeline(a, "rectify")[1]["rectify"]["page"]
        w.writerow(
            [Path(s).stem, "rectify", int(page["found"])]
            + [v for pt in (page.get("corners") or []) for v in pt]
        )
