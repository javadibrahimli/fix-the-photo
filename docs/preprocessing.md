# Corrections: algorithms and measurements

All corrections are classical image processing (OpenCV and NumPy); no learned model is used, except in the
explicitly marked `scan_ocr` variant.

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
| `orient` | quarter-turn so that the content is upright, from three classical cues (below) | How much does the orientation alone help? |
| `scan` | all geometric and photometric stages below, orientation by `orient`'s method | What does a complete scan app give? |
| `scan_ocr` | as `scan`, reading direction from Tesseract when installed | Upper reference for orientation (hybrid, not classical) |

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

## Orientation without OCR

The quarter turn is decided from three cues, all computed on connected components and none of them reading any
text. They are tried in order; the first cue with clear evidence decides, and when none has, the image is left
unchanged.

**Text axis.** Characters group into lines only along the true text axis. The first two cues are computed as the
image stands and after a 90 degree turn, and the axis with more evidence is taken (characters on shared lines x
|glyph score| + 5 x |decimal votes up - down|). The cues then pick between the two directions on that axis.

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
4. Decides with at least 3 votes, 80% of them agreeing.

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

**Orientation, clean images.** The 100 clean dev images, each turned by 0, 90, 180 and 270 degrees
(`eval_orientation.py --subset dev`), all three cues:

| | Correct | Wrong | Left unchanged |
|:---|:---:|:---:|:---:|
| ChartQA | 100.0% | 0% | 0% |
| TableVQA | 77.5% | 1.3% | 21.3% |
| All | 91.0% | 0.5% | 8.5% |

With the glyph cue alone the result was 89.5% / 0% / 10.5%. Clean tables are the hard case: many contain few
letters on shared lines and no decimal numbers.

**Orientation, real photos.** The 296 registered dev photos after `rectify`
(`eval_orientation.py --subset dev --photos rectify`):

| | Correct | Wrong | Left unchanged |
|:---|:---:|:---:|:---:|
| Rotated photos (163) | 73.6% | 6.1% | 20.2% |
| Upright photos (133) | 98.5% stay upright | 1.5% | |
| All 296, three cues | 66.6% | 4.1% | 29.4% |
| All 296, glyph cue alone | 53.0% | 2.7% | 44.3% |

The glyph cue decides 165 photos, decimal points 22, bars 22, and 87 are left unchanged; the text axis is right
for 90.5%. Rectification comes first because the cues work on a fronto-parallel page.

**Orientation, held-out photos.** The 1,496 registered photos of the main subset after `rectify`
(`eval_orientation.py --subset main --photos rectify`), measured once with the frozen code:

| | Correct | Wrong | Left unchanged |
|:---|:---:|:---:|:---:|
| Rotated photos (821) | 65.5% | 6.7% | 27.8% |
| Upright photos (675) | 93.6% stay upright | 6.4% | |
| ChartQA, rotated (566) | 69.4% | 6.9% | 23.7% |
| TableVQA, rotated (255) | 56.9% | 6.3% | 36.9% |

The glyph cue decides 810 photos, decimal points 186, bars 113, and 387 are left unchanged; the text axis is right
for 89.0%. The held-out results are clearly below the development results (73.6% corrected, 1.5% of upright photos
turned), so the thresholds are somewhat fitted to the development photos.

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
