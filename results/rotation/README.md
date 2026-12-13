# Quarter-turn orientation

Use `rectify+orient_ensemble` to rectify the document and then correct its reading direction. Orientation selects a lossless quarter turn of the rectified array. The preceding perspective warp resamples the source. To skip the perspective warp, use `orient_ensemble` alone. Apply EXIF orientation once when decoding an image.

```python
from PIL import Image, ImageOps
import numpy as np
from bbl.preprocess import apply_pipeline

with Image.open("input.jpg") as source:
    rgb = np.asarray(ImageOps.exif_transpose(source).convert("RGB"))
output, info = apply_pipeline(rgb, "rectify+orient_ensemble")
Image.fromarray(output).save("upright.png")
print(info["orient_ensemble"]["orientation"])
```

## Results

| Set | Previous OCR backup | Ensemble | Initially upside down corrected | Initially upright harmed |
| --- | ---: | ---: | ---: | ---: |
| Dev, registered | 293/296 | 296/296 | 51/51 | 0/133 |
| Main100 | 99/100 | 100/100 | 14/14 | 0/49 |
| Fresh100 | Unmeasured | 98/100 | 15/15 | 1/47 |

After deduplication, 444 of 446 distinct registered JPEGs ended upright. Development examples were used to select thresholds. Fresh100 is the better estimate for unseen images in the same source split. Its two errors were `ChartQA-test_augmented-2-2226` and `TableVQA-fintabnetqa-3-108`. In both, neither model voting nor OCR resolved the disagreement, and the classical turn was wrong. [Detailed results](summary.txt)

On 12 matched OCR candidates, the mean orientation time dropped from 16.536 s to 9.552 s (42% lower). The median dropped from 13.403 s to 5.067 s. Some inputs still took longer when both model and OCR ran. This is a small, deliberately difficult sample under concurrent CPU load.

## Setup

From a source checkout with the usual project dependencies, install the optional runtime and verify the model.

```sh
python3 -m pip install '.[orientation]'
python3 scripts/get_orientation_model.py
```

The downloader verifies the SHA-256 digest of the official [PaddlePaddle PP-LCNet_x1_0_doc_ori ONNX model](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/tree/7330ab7039123e46af2dc03154b9969aa412c61d) (Apache-2.0). The local model in `.models/` is ignored by Git. Run the examples from the checkout. Install Tesseract with `eng` and `osd` for the final fallback. Images stay local. Without the model or runtime the new path falls back to the existing `orient_ai` decision. A checksum mismatch raises an error. The original `orient` and `orient_ai` remain available.

## Decision process

1. Keep the existing two-view classical result when its score is at least 0.90 on a detected page or 0.95 on a photo with no verified page. Scores are decision thresholds, not calibrated probabilities.
2. On uncertain results with at least 20 glyph votes, sample nine square regions on a regular grid. Each spans 35% of the short side, retaining small print in dense tables. Accept a class with six or more supporting regions and mean score at least 0.65.
3. Otherwise compare a center crop with a full-page thumbnail. Classify each in all four orientations and undo the probe rotations before averaging. Both views must select the same class with score at least 0.60. Convert input angle to the inverse clockwise correction.
4. If still unresolved, use the existing Tesseract gate and preserve the classical result when OCR abstains. The chosen angle is applied only once. The scan demo accepts `--orientation ensemble` and respects `--rotate` overrides. Its resize, warp and photometric stages differ from this benchmark.

## Protocol

The previous method is the recorded `rectify+orient_ai` run at fabce3e. The benchmark checks identical JPEG hashes and logged corners for each paired observation. It projects the registered digital top edge through rectification before testing the quarter turn. An orientation counts as correct if that edge ends up within 45 degrees of horizontal and points right. This tests reading direction, not exact deskew, OCR accuracy or downstream visual question answering.

Dev has 400 entries, including duplicates and 104 without valid registration. The 296 registered entries were used to fit the existing classical weights. Main100 has 50 ChartQA and 50 TableVQA groups. Errors from both sets informed development. Group100 takes the next 50 registered groups per benchmark in the same deterministic hash order, excluding the earlier 100 groups. Four JPEGs were byte-identical to earlier inputs despite distinct group IDs. Fresh100 retains the 96 distinct new images and takes four replacements in hash order to restore a 50/50 balance. The original Group100 also scored 98/100. The optional group100.csv cache supplies unchanged predictions when creating Fresh100. Regenerate Group100 first if the code or environment has changed. The new decision rule was fixed before this additional run. The broader source split has previously been used for development in the project. No pre-change run was recorded for Fresh100.

## Reproduction

Use Python 3.11, NumPy 1.26.4, ONNX Runtime 1.22.0 and Tesseract 5.5.1. Match the previous OpenCV version within each comparison. Dev and timing used 4.11.0. Both 100-photo sets used 5.0.0.93.

```sh
python3 scripts/measure_rotation.py dev ../WildDoc_images_400 results/rotation/dev.csv
python3 scripts/time_orientation.py ../WildDoc_images_400 > results/rotation/timing.csv
# Switch to the project's pinned OpenCV environment.
python3 scripts/measure_rotation.py main100 ../WildDoc_images_2000 results/rotation/main100.csv --workers 2
python3 scripts/measure_rotation.py group100 ../WildDoc_images_2000 results/rotation/group100.csv --workers 2
python3 scripts/measure_rotation.py fresh100 ../WildDoc_images_2000 results/rotation/fresh100.csv --workers 2
python3 scripts/summarize_rotation.py
```

Timing compares the orientation stage alone on the same rectified arrays, with model loading and page detection excluded. It takes the first 12 distinct registered JPEG hashes in sorted order among prior OCR candidates and alternates method order. Runs shared CPU resources with other tests. These numbers are workload-specific. Per-photo CSV times include concurrent worker load and identical JPEGs reuse a prediction.
