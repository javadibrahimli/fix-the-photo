# Reproduce the scan comparison

Run commands from the repository root. The CSVs contain measurements and identifiers.
The original WildDoc images are excluded. Use the same unmodified JPEGs at the paths in
[sample.txt](sample.txt). Python dependencies include NumPy, pandas and OpenCV.

## Verify the published data

```sh
python3 benchmark/compare_speed.py
python3 benchmark/platforms.py
```

The first script checks all 300 shape and pixel digests and the serialized processing
metadata, then regenerates optimization.csv. The second summarizes the three-repeat
timings and geometry records and checks the old and new corner decisions against
corners.csv. Geometry uses the first Apple trial and the recorded Python corners.
The original registered content polygons were local research inputs. The published
geometry.csv supports reaggregation without those polygons.

## Rerun locally

Use a fresh checkout and preserve the published CSVs before replacing them.
Use the same machine and environment for both revisions. Run the commands sequentially
with other workloads idle. The published measurements had some concurrent load.

```sh
git worktree add --detach ../ftp-baseline 1d03d75
mkdir -p ../ftp-baseline/benchmark
cp benchmark/check_speed.py benchmark/sample.txt ../ftp-baseline/benchmark/
ln -s "$PWD/WildDoc_images_2000" ../ftp-baseline/WildDoc_images_2000
(cd ../ftp-baseline && python3 benchmark/check_speed.py benchmark/before.csv)
cp ../ftp-baseline/benchmark/before.csv benchmark/
python3 benchmark/check_speed.py benchmark/after.csv
python3 benchmark/compare_speed.py
python3 benchmark/rectify.py > benchmark/rectify.csv
python3 benchmark/corners.py
```

On macOS with the Vision framework and command line tools installed, run the Apple comparison.
The published build used the macOS 15.5 SDK. The rectangle request takes the first candidate.
Core Image renders the perspective correction with the software renderer.

```sh
clang -O2 -fobjc-arc -isysroot "$(xcrun --show-sdk-path)" benchmark/apple.m \
  -framework Foundation -framework Vision -framework CoreImage \
  -framework CoreGraphics -framework ImageIO -o /tmp/ftp-vision-bench
/tmp/ftp-vision-bench > benchmark/vision.csv
python3 benchmark/platforms.py
```

The scripts do not regenerate geometry.csv. If new detections differ, do not attribute
the original geometry scores to the new run.
