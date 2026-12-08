# Corrections: algorithms and measurements

Most corrections are classical image processing (OpenCV and NumPy). The `orient_auto` and `scan_ocr` variants use
installed Tesseract locally when available, then fall back to the classical orientation cues; `orient` and `scan`
remain entirely classical.

| File | Contents |
|:---|:---|
| [`bbl/preprocess/scan.py`](../bbl/preprocess/scan.py) | All algorithms, and the RGB functions the harness calls |
| [`bbl/preprocess/document_scan.py`](../bbl/preprocess/document_scan.py) | The corrections registered for `run_eval.py` |
| [`scripts/scan_demo.py`](../scripts/scan_demo.py) | Per-stage before/after panels for visual inspection |
| [`scripts/match_clean.py`](../scripts/match_clean.py) | Reference geometry for each photo, by registration to its clean image |
| [`scripts/eval_orientation.py`](../scripts/eval_orientation.py) | Orientation accuracy on turned clean images and on real photos |
| [`scripts/eval_corners.py`](../scripts/eval_corners.py), [`scripts/tune_page_detector.py`](../scripts/tune_page_detector.py) | Page detection against hand-labelled corners |
| [`scripts/accuracy_by_rotation.py`](../scripts/accuracy_by_rotation.py) | Model accuracy split by photo rotation |
| [`scripts/oracle_warp.py`](../scripts/oracle_warp.py) | Perfect-geometry upper bound: each photo warped onto its clean image |

## The corrections

Each correction isolates one effect. Corrections chain with `+` and run left to right; when one finds no reliable
evidence (no page, no clear text direction) it returns the image unchanged and records why.

| Name | Steps | Question it answers |
|:---|:---|:---|
| `crop` | page detection, axis-aligned crop | How much does zooming in on the page help? |
| `rectify` | page detection, homography to a rectangle with the quad's aspect ratio | How much does removing perspective help, beyond the zoom? |
| `rectify_a4` | as `rectify`, output snapped to 1 : 1.414 when the quad's long/short ratio is 1.15 to 1.75 | Does the true page aspect matter? |
| `orient` | quarter-turn from three classical cues (below), no OCR | What does the OCR-free orientation method achieve? |
| `orient_auto` | Tesseract OSD/readability when installed, with classical fallback | How much does the best local orientation method help? |
| `scan` | all geometric and photometric stages below, classical orientation | What does a fully classical scan pipeline give? |
| `scan_ocr` | as `scan`, but reading direction may come from installed Tesseract | What does the hybrid full pipeline achieve? |

`crop` and `rectify` use the same page detection, so their difference is the effect of the geometry alone
(research question 2). The per-photo log (`info` in `predictions.jsonl`) stays below 2 KB.

## Stages of the full pipeline

| Stage | Algorithm and decision |
|:---|:---|
| Corners | Multi-threshold Canny and low-saturation paper segmentation; check silhouette contrast, area and corner geometry. Curved silhouettes use hull proposals; straight edge proposals use Welsch line refinement. A bounded 500-pixel, three-iteration colour graph cut refines the silhouette to keep shadowed paper. Candidates are ranked by a weighted score; a close runner-up makes the detector abstain. |
| Perspective | Map the accepted corners to a rectangle with a homography; otherwise keep the photo. |
| Orientation | See below. |
| Deskew | Character-component projection energy with Hough verification; conflicting estimates are rejected. |
| Background | Pixels outside the detected paper silhouette are set to white. |
| Curved boundary | Four anchored cubic boundary offsets and a Coons-patch inverse remap, with bounded displacement, consistent fits and a positive sampled Jacobian; otherwise skipped. |
| Denoising | Weak-gradient noise estimate; bilateral filter only above a threshold. |
| Illumination | One global gamma (0.95 to 1.00) from bright, unsaturated paper pixels; no local shadow removal. |
| Sharpening | One mild thresholded unsharp mask, only for moderate blur and low noise. |
| Text branch | Grayscale and Sauvola binarisation, written by the demo only; the model always receives the colour image. |

The boundary correction follows the boundary-interpolation idea of Tsoi and Brown,
[Geometric and Shading Correction for Images of Printed Materials (CVPR 2004)](https://www.cse.yorku.ca/~mbrown/pdf/cvpr04_tsoi.PDF),
with a lightweight polynomial Coons approximation instead of their full surface model.

## Classical orientation fallback

When Tesseract is unavailable or its confidence is insufficient, the quarter turn combines a text-axis estimate
with three semantic direction cues, all computed from connected components without reading any text. The axis
estimate can identify vertical text but cannot resolve which end is up; glyphs, punctuation, or bar anchoring must
still provide direction evidence. If the axis or direction is uncertain, the image is left unchanged.

**Text axis.** Characters group into lines only along the true text axis. The first two cues are computed as the
image stands and after a 90 degree turn, and the axis with more evidence is taken (characters on shared lines x
|glyph score| + 5 x |decimal votes up - down|). The winning axis must exceed the other by at least 30% of total
axis evidence; if nonzero evidence is too close, orientation is left unchanged rather than guessing. The cues then
pick between the two directions on that axis. A separate component-neighbor/projection check may supply a
confident vertical-axis hint; it is used only to select the axis and never to guess the reading direction. The
accepted hints matched the reference axis on all 42 dev photos and all 229 main photos where this check accepted.

**1. Glyph baselines.** Latin letters and digits stand on a common baseline: their bottoms line up, while
ascenders (b, d, h, l, t), capitals and digits make the top edge of a text line ragged; descenders (g, j, p, q, y)
are rarer. Among the characters of one line, tops therefore scatter more than bottoms, and a half turn swaps the two.

1. Character-sized connected components are taken from a Sauvola binarisation; long rules and large chart fills
   are removed first, and dots, commas and hyphens are dropped.
2. For each character, its neighbours on the same line are the components that overlap it vertically by at least
   half and lie within four character heights horizontally.
3. `score = (top scatter - bottom scatter) / (top scatter + bottom scatter)` against the neighbours' median top and
   bottom; positive means upright.
4. Decides when |score| >= 0.20 with at least 30 characters on shared lines.

**2. Decimal points and commas.** A point or comma between two characters of a line sits at the bottom of the
line; after a half turn it sits at the top. Charts and tables are full of numbers such as `12.5` and `1,250`, so
this cue often decides when the glyph cue is too weak.

1. The image is brought to 1,300 pixels on its longer side (enlarged if smaller, so that small labels survive the
   binarisation) and binarised with Sauvola; long rules are removed.
2. A mark is a component 0.12 to 0.5 times the median character height, not wider than about twice its height.
   Marks with another component directly above or below them (the dots of i and j, colons, the circles of %) are
   ignored.
3. A mark counts only with a character on each side, at most one character height away, the two characters
   overlapping each other vertically. Its position is `(mark centre - line top) / line height`: above 0.65 is a vote
   for upright, below 0.35 a vote for upside down.
4. Decides with at least 4 votes, 80% of them agreeing.

**3. Bar anchoring.** In a bar chart every bar starts at the same baseline and ends at a different height.

1. Saturated colour regions (HSV saturation > 60, value > 40) are opened with a 5 x 5 kernel; rectangular
   components (filling more than 70% of their box) are kept as bars.
2. Bars are vertical when their widths vary less than their heights, otherwise horizontal.
3. The anchored end has a small spread and the free end a large one (median absolute deviation of the end
   coordinates): `score = (free spread - anchored spread) / (free spread + anchored spread)`; anchored at the
   bottom or left means upright.
4. Decides when |score| >= 0.5 with at least 3 bars whose lengths differ by at least a tenth of the median length.

All thresholds were chosen on the development subset only.

## Reference geometry without hand labels

ChartQA and TableVQA photos are pictures of known clean images. `match_clean.py` matches SIFT features between
the photo and its clean image (Lowe's ratio test, 0.75) and fits a homography with MAGSAC. It accepts the fit with
at least 30 inliers and a convex, non-degenerate quadrilateral. This gives, for every accepted photo, where the
four corners of the clean content lie and which quarter turn makes the photo upright.

| Subset | Photos | Registered | Not upright (of registered) |
|:---|:---:|:---:|:---:|
| `main` (evaluation) | 2,000 | 1,496 (74.8%) | 55% |
| `dev` (development) | 400 | 296 (74.0%) | 55% |

Registration fails mostly on `vwtq_syn` (4% registered; its photos do not match the released clean tables) and on
strongly crumpled pages. Accuracies computed with this reference therefore cover the registered photos only. The
quadrilateral is the printed content, not the paper edge.

## Measurements

**Orientation, clean images (historical baseline).** Before adding the conservative axis gate, the 100 clean dev
images, each turned by 0, 90, 180 and 270 degrees (`eval_orientation.py --subset dev`), all three cues:

| | Correct | Wrong | Left unchanged |
|:---|:---:|:---:|:---:|
| ChartQA | 100.0% | 0% | 0% |
| TableVQA | 77.5% | 1.3% | 21.3% |
| All | 91.0% | 0.5% | 8.5% |

With the glyph cue alone the result was 89.5% / 0% / 10.5%. Clean tables are the hard case: many contain few
letters on shared lines and no decimal numbers.
These figures are historical; the clean reference images were unavailable for a fresh run after the axis gate.

**Classical orientation fallback, real photos.** The existing axis check was evaluated on the 400-photo dev
folder, then frozen before checking the 2,000-photo folder. Only registered photos are scored:

| Set / photos | Rotated: fixed correctly | Rotated: wrong turn | Rotated: left unchanged | Upright: stayed upright |
|:---|:---:|:---:|:---:|:---:|
| Dev (296; 163 rotated, 133 upright) | 71.8% | 2.5% | 25.8% | 98.5% |
| Main (1,496; 821 rotated, 675 upright) | 63.1% | 4.0% | 32.9% | 95.6% |

On the dev set, the fresh pre-change baseline had 14 wrong turns; the final rule has 6. The earlier evidence gate
alone had 7, so the component-alignment hint removed one more wrong turn without changing the abstention count.
The all-photo outcomes are 63.5% correct, 2.0% wrong, and 34.5% unchanged on dev; on main they are 65.1%
correct, 4.2% wrong, and 30.7% unchanged. The main result is validation only; no thresholds were tuned on it.
Rectification comes first because the cues work on a fronto-parallel page.

The historical main baseline reported 6.7% wrong turns on rotated photos and 6.4% on upright photos. The
classical fallback reduces wrong turns to 4.0% and 4.4%, respectively, while leaving more rotated photos
unchanged. The OCR-assisted `orient_auto` results are reported separately below.

**OCR-assisted orientation, real photos.** `orient_auto` tries installed Tesseract OSD and four-rotation text
readability, then falls back to the classical method:

| Set / photos | Rotated: fixed correctly | Rotated: wrong turn | Rotated: left unchanged | Upright: stayed upright |
|:---|:---:|:---:|:---:|:---:|
| Dev (296; 163 rotated, 133 upright) | 95.7% | 1.8% | 2.5% | 98.5% |
| Main (1,496; 821 rotated, 675 upright) | 96.5% | 1.0% | 2.6% | 98.2% |

The all-photo outcomes are 285 correct, 5 wrong, and 6 unchanged on dev; on main they are 1,432 correct, 20 wrong,
and 44 unchanged. Compared with the classical fallback, wrong turns fell from 6 to 5 on dev and from 63 to 20 on
main; the historical pre-gate main baseline was about 98 wrong turns, inferred from its rounded rates. The OCR
method is slower and depends on local Tesseract; without it, `orient_auto` safely uses the classical fallback.

**Page detection.** 150 held-out photos of the Roboflow
[Paper Corner Detection](https://universe.roboflow.com/yolov8-paper/paper-corner-detection-axcjx/dataset/2)
labels (public domain; documents held in hand in front of varied backgrounds):

| Accepted | Correct (IoU >= 0.9) | Wrong, of accepted (IoU < 0.8) | Median corner error |
|:---:|:---:|:---:|:---:|
| 72.7% | 36.7% of all photos | 35.8% | 2.2% of the diagonal |

Most wrong detections are too large: the detector follows an edge in the background (a wall, a table edge) and
the true page lies inside (over all 850 labelled photos, 78% of the wrong detections keep at least 95% of the page
and 6% cut off more than a fifth of it).
`tune_page_detector.py` re-weights the candidate score on the train split of the same labels.

**Classical detector tuned against clean-image references.** The 400-photo dev subset was used to tune only the
candidate score weights and abstention thresholds; the candidate-generation algorithm is unchanged. The settings
were then frozen and evaluated on the 2,000-photo main subset. The reference is the mapped boundary of the clean
digital image, not the physical paper edge. Only photos with valid SIFT registration are scored:

| Set | Detector | Accepted references | Correct (IoU >= 0.9), of all registered | Wrong (IoU < 0.8), of accepted | Median corner error (% diagonal) |
|:---|:---|---:|---:|---:|---:|
| Dev (296 registered) | Previous | 243 | 88 (29.7%) | 90 / 243 (37.0%) | 3.65 |
| Dev (296 registered) | Tuned | 231 | 89 (30.1%) | 74 / 231 (32.0%) | 3.32 |
| Main (1,496 registered) | Previous | 1,267 | 467 (31.2%) | 450 / 1,267 (35.5%) | 3.57 |
| Main (1,496 registered) | Tuned | 1,206 | 475 (31.8%) | 381 / 1,206 (31.6%) | 3.27 |

Across all photos, including those without a valid reference, the tuned detector accepted 295 / 400 dev photos
(73.8%) and 1,538 / 2,000 main photos (76.9%), down from 323 (80.8%) and 1,642 (82.1%). On the held-out main
references it found eight more correct quadrilaterals and made 69 fewer wrong detections, while abstaining more
often. This is a modest improvement in content-boundary coverage and error rate, not a guarantee of correct
corners on every photo. The metric does not establish accuracy on the physical sheet corners.

Reproduce the tuned measurements with:

```bash
python -m scripts.eval_content_corners --subset dev --image-dir WildDoc_images_400
python -m scripts.eval_content_corners --subset main --image-dir WildDoc_images_2000
```

**Perfect geometry.** How much accuracy is left for better geometry? `oracle_warp.py` warps each registered dev
photo onto its clean image using the SIFT matches: once with the homography, once with the homography plus a
thin-plate spline fitted to the remaining match offsets, which also removes page curvature (the spline is kept
only where it matches the clean image better). The model then answers these images
(`run_eval.py --pipeline raw --image-dir data/oracle/dev/tps`). On the 296 registered dev photos
(`accuracy_by_rotation.py`, column `registered`):

| Input | Accuracy |
|:---|:---:|
| Raw photo | 72.0 |
| `rectify+orient` (three cues) | 84.8 |
| Perfect quarter turn, no page correction (`oracle_orient`) | 85.1 |
| Perfect homography | 87.5 |
| Perfect homography and curvature | 87.5 |
| Clean image | 90.0 |

Our corrections come within 2.7 points of perfect geometry. Removing page curvature adds nothing over a homography,
so a learned dewarping model would not help on these photos; the last 2.5 points to the clean image are photo
quality (blur, lighting, resolution), not geometry.

**The full scan pipeline.** Deskew, background whitening, boundary flattening, denoising, illumination and
sharpening on top of the same geometry and orientation (`scan`) give 76.8 on the 400 dev photos, against 78.5
without them (`rectify+orient`, glyph and decimal cues). They are therefore not part of the evaluated system.

## Development and evaluation discipline

- Thresholds and weights are chosen on the development subset (`configs/subset_dev.json`, no question shared
  with `main`) and on the Roboflow train split. The main subset is run with frozen code only.
- The ten photos the first prototype was tuned on include three questions of the main subset
  (ChartQA test_human 8, 14 and 18); they are reported separately.

## Commands

```bash
python scripts/make_subset.py configs/subset_dev.json         # dev subset, disjoint from main
python scripts/match_clean.py --subset dev                    # reference geometry
python scripts/eval_orientation.py --subset dev               # turned clean images
python scripts/eval_orientation.py --subset dev --photos rectify
python scripts/eval_orientation.py --subset dev --photos rectify --image-dir WildDoc_images_400 --output results/dev/orientation_photos_rectify_400_table_axis.csv
python scripts/eval_orientation.py --subset main --photos rectify --image-dir WildDoc_images_2000 --output results/main/orientation_photos_rectify_2000_table_axis.csv
python scripts/eval_orientation.py --subset dev --photos rectify --image-dir WildDoc_images_400 --orientation-mode auto --output results/dev/orientation_photos_rectify_400_auto.csv
python scripts/eval_orientation.py --subset main --photos rectify --image-dir WildDoc_images_2000 --orientation-mode auto --output results/main/orientation_photos_rectify_2000_auto.csv
python scripts/eval_corners.py --data "<Roboflow export>" --split valid test
python scripts/scan_demo.py --input data/images --limit 40    # visual inspection, writes results/scan_demo/
python scripts/run_eval.py --subset dev --pipeline rectify+orient
python scripts/accuracy_by_rotation.py --subset dev --runs raw rectify+orient
python scripts/oracle_warp.py --subset dev                    # perfect geometry, writes data/oracle/dev/
python scripts/run_eval.py --subset dev --pipeline raw --image-dir data/oracle/dev/tps --tag _oracle_tps
```

`scan_demo.py` writes, for each photo, every intermediate stage, a before/after panel per stage and an
`index.html` to browse them. Its outputs are derived from WildDoc photos and stay in `results/` (ignored by git).

Images derived from WildDoc may be used for academic purposes only; the repository contains one downscaled
example ([`assets/scan_example.jpg`](assets/scan_example.jpg)) made from development photos.
