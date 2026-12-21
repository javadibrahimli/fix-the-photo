# Handwriting orientation benchmark

## Data and protocol

The [GNHK page-level test split](https://huggingface.co/datasets/radhakrishnadeshpande/gnhk-pagelevel/tree/main/data)
contains 172 rows. We treated the EXIF-adjusted image as upright and limited the long side to
1,500 pixels. Rows 0–31 were used for development. Evaluation uses rows 32–171, with rotations
applied after resizing. Indices are zero-based. The expected turn is clockwise.

| Artifact | Contents |
|---|---|
| [Upright and inverted](handwriting-3.3.0.csv) | 344 rows, including 64 development trials. Filter by `split=evaluation` for the 280 matched cases. |
| [Sideways](sideways-3.3.0.csv) | 280 evaluation cases. No earlier baseline is available for these two angles. |
| [Kotlin replay inputs](../../android/app/src/test/resources/rotation-scores.csv) | Per-view scores for 344 upright and inverted inputs. Eight global probes precede nine patches and their nine inverses. |
| [Kotlin tests](../../android/app/src/test/java/com/fixthephoto/mobile/data/scan/RotationConsensusTest.kt) | Replay the raw model scores and check turn alignment, blank pages, ties and inversion bias. |

A decision of `-1` or `None` means abstention. The applied rotation is then 0°.
A no-op is correct on upright inputs only. No abstentions are removed from accuracy.
The earlier baseline uses the desktop fusion reference with the page-found flag set,
before OCR. It checks PP-LCNet only for weak predictions with at least 20 character votes.
The baseline decisions are archived here. The replay script below runs the new method only.

## Reproduction

From the repository root, use Python with NumPy, Pillow, PyArrow, ONNX Runtime and
OpenCV 4.12. Supply the unmodified test parquet. The benchmark checks its SHA-256 digest.

```sh
python3 benchmark/rotation/summarize.py
python3 android/tools/handwriting.py /path/to/test-00000-of-00001.parquet > /tmp/turns.csv
python3 android/tools/rotation_examples.py /path/to/test-00000-of-00001.parquet
```

The desktop script uses the [bundled model](../../android/app/src/main/assets/orientation/doc.onnx).
The [Android app](../../android/README.md) uses the same weights with OpenCV and ONNX Runtime on Android.
Device camera, page detection, OCR, power use and latency are outside this test.

## Gallery sources

Photographs from [GNHK](https://github.com/GoodNotes/GNHK-dataset), Alex W. C. Lee,
Jonathan Chung and Marco Lee, GoodNotes, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
See [GNHK: A Dataset for English Handwriting in the Wild](https://doi.org/10.1007/978-3-030-86337-1_27),
ICDAR 2021. The [gallery](../../docs/assets/rotation/) contains resized, rotated and JPEG-encoded
derivatives. Each after image uses the model decision. The selected successes illustrate the
method and are not a random sample.

| Row | Original | Clockwise correction |
|---:|---|---:|
| 34 | eng_AS_022.jpg | 180° |
| 43 | eng_AS_051.jpg | 90° |
| 50 | eng_AS_075.jpg | 270° |
| 109 | eng_EU_227.jpg | 0° |
| 133 | eng_EU_319.jpg | 180° |
| 139 | eng_NA_018.jpg | 270° |
| 142 | eng_NA_032.jpg | 180° |
| 143 | eng_NA_034.jpg | 90° |
