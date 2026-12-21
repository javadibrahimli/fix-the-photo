#!/bin/bash
# Run from Android root after Gradle has installed its wrapper.
set -eo pipefail
cd "$(dirname "$0")/../.."
work=$(mktemp -d)
echo "Results in $work"
src=app/src/main/java/com/fixthephoto/mobile/data/scan
patch -o "$work/old.kt" "$src/PageDetector.kt" < tools/corners/baseline.patch
for seed in 381 9417; do
    python3 tools/corners/cases.py "$work/$seed" "$seed"
    cat "$work/$seed/paths.txt" >> "$work/list"
done
BASELINE="$work/old.kt" bash tools/corners/measure.sh "$work/list" All > "$work/before.csv"
bash tools/corners/measure.sh "$work/list" All > "$work/after.csv"
python3 - "$work" <<'PY'
from pathlib import Path
import sys, csv, json, subprocess
root = Path(sys.argv[1])
for phase in ['before','after']:
    with open(root/(phase+'.csv')) as f:
        rows = csv.DictReader(f)
        for seed in ('381','9417'):
            folder = root/seed
            with open(folder/(phase+'.csv'),'w') as out:
                writer = csv.DictWriter(out,rows.fieldnames)
                writer.writeheader()
                for name in json.loads((folder/'truth.json').read_text()):
                    row = next(rows)
                    assert row['id']==name
                    writer.writerow(row)
for seed in ('381','9417'):
    folder = root/seed
    print(seed,flush=True)
    subprocess.run([sys.executable,'tools/corners/score.py',folder/'truth.json',
                    folder/'before.csv',folder/'after.csv'],check=True)
PY
