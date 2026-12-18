# Method details and measurements

All corrections are classical image processing with OpenCV and NumPy. The only exception is the optional
`orient_auto` variant, which asks a locally installed Tesseract for the reading direction; it is a reference, not
part of the evaluated system (`rectify+orient`).

| File | Contents |
|:---|:---|
| [`bbl/preprocess/pipelines.py`](../bbl/preprocess/pipelines.py) | The corrections registered for `run_eval.py` |
| [`bbl/preprocess/geometry.py`](../bbl/preprocess/geometry.py) | Page detection, texture generator, spill refit, rectification, crop, skew estimation, boundary flattening |
| [`bbl/preprocess/screen.py`](../bbl/preprocess/screen.py) | Screen window: a chart or table on a monitor |
| [`bbl/preprocess/page_candidates.py`](../bbl/preprocess/page_candidates.py) | Pages cut by the image frame, and the surface veto |
| [`bbl/preprocess/fallback.py`](../bbl/preprocess/fallback.py) | Analysis view for photos without a detected page |
| [`bbl/preprocess/orientation/evidence.py`](../bbl/preprocess/orientation/evidence.py) | Character-sized connected components |
| [`bbl/preprocess/orientation/cues.py`](../bbl/preprocess/orientation/cues.py) | Text axis, glyph baselines, decimal points, bar anchoring, and the rule-based cascade |
| [`bbl/preprocess/orientation/charshape.py`](../bbl/preprocess/orientation/charshape.py) | Character-shape vote |
| [`bbl/preprocess/orientation/fusion.py`](../bbl/preprocess/orientation/fusion.py) | Features and the two-stage decision |
| [`bbl/preprocess/orientation/ocr.py`](../bbl/preprocess/orientation/ocr.py) | Tesseract reading direction (used by the AI backup) and the adapter of the rule-based cascade |
| [`bbl/preprocess/page_ai.py`](../bbl/preprocess/page_ai.py) | AI backup: neural corner detector, used only when no page is found |
| [`bbl/preprocess/orientation/document.py`](../bbl/preprocess/orientation/document.py) | AI backup: PP-LCNet document-orientation classifier, used only when the classical decision is not clear |
| [`bbl/corrections.py`](../bbl/corrections.py), [`data/benchmark_corrections.csv`](../data/benchmark_corrections.csv) | Benchmark errors found, applied only where stated |
| [`bbl/preprocess/photometric.py`](../bbl/preprocess/photometric.py), [`scan.py`](../bbl/preprocess/scan.py) | Photometric stages and the full scan pipeline (measured, not used) |

## Corrections

Corrections chain with `+` and run left to right. When one finds no reliable evidence it returns the image
unchanged and records why in the per-photo log (`info` in `predictions.jsonl`). A later step can read what an
earlier one found: `orient` knows whether `rectify` found a page.

| Name | Steps | Question it answers |
|:---|:---|:---|
| `crop` | page detection, axis-aligned crop | How much does zooming in on the page help? |
| `rectify` | page detection, homography to a rectangle with the aspect ratio of the page | How much does removing perspective help? |
| `rectify_a4` | as `rectify`, snapped to 1 : 1.414 when the long/short ratio is 1.15 to 1.75 | Does the true page aspect matter? |
| `orient` | quarter turn from the two-stage decision below | What does classical orientation achieve? |
| `rectify_ai` | as `rectify`; when no page is found, a neural corner detector proposes the corners | How much does a neural page backup add? |
| `orient_ai` | as `orient`; when the decision is not confident, Tesseract's reading direction decides | How much does a neural orientation backup add? |
| `orient_ensemble` | as `orient`; below probability 0.9 (0.95 without a page) the PP-LCNet classifier decides, Tesseract only if it does not agree with itself | Does a document-orientation classifier do better than OCR? |
| `orient_rules` | quarter turn from the rule-based cascade | Baseline for `orient` |
| `orient_auto` | Tesseract orientation and readability when installed, rules as fallback | How close is a neural OCR engine? |
| `scan`, `scan_ocr` | all geometric and photometric stages | What does a full scan-app pipeline give? |

## Page detection and rectification

| Stage | Algorithm |
|:---|:---|
| Candidates | Gaussian smoothing and Canny edges at three threshold pairs, closed morphologically; paper masks from bright, low-saturation pixels at five thresholds around the Otsu level |
| Quadrilaterals | The 25 largest contours of every source, their convex hulls, Douglas-Peucker approximation at four tolerances; only convex quadrilaterals covering at least 15% of the image are kept |
| Refinement | Each side is refitted to nearby edge pixels with a robust (Welsch) line fit |
| Ranking | Weighted score of edge support, contrast across the boundary, area, distance from the image border and paper colour inside; the best candidate is accepted above a threshold unless a different runner-up is close |
| Border-text veto | A candidate that touches the image border is rejected when text is dense just inside its border and the paper mask hardly changes across it: such a border cuts through the page or follows the desk |
| Surface veto | A candidate whose only contact with the image border is two single corners on opposite edges is rejected when its sides lack evenly distributed edge support and paper lies on neither side of them, or when its inside is mostly not paper: it follows the desk |
| Spill refit | A side with no paper edge under it is moved inwards to a parallel line with edge support, provided the strip between the two lines has the colour of the background (nearest of sampled background and paper colours in Lab) and almost no text |
| Rectification | Homography from the four corners to a rectangle with the measured side lengths, bicubic warp |

When no candidate is accepted, three more generators are tried in this order; the first that finds a page wins.

| Generator | For | Algorithm |
|:---|:---|:---|
| Screen window | A chart or table on a monitor | The print is removed by a morphological closing; bright regions at five thresholds and three openings give convex quadrilaterals, whose sides are refitted to the region outline. Every side must have a dark surround (the bezel) and the region must fill the quadrilateral; a side that is bright on both sides near the image border is moved onto the border |
| Texture | White paper on a light table | Laws texture energy (E5E5, S5S5, R5R5, E5S5, S5E5) in a window of 2% of the image; regions that are smooth (below the Otsu level of the energy) and bright become extra paper masks for the same quadrilateral search |
| Page cut by the frame | A sheet that runs out of the photo | The visible sides of the paper silhouette are fitted with probabilistic Hough segments that lie on edges; the image border supplies one or two missing sides. The quadrilateral must match the silhouette (IoU of at least 0.9), and the part beyond the photo is filled with white |

The weights and thresholds were tuned on the train split of hand-labelled page corners outside WildDoc
(Roboflow Paper Corner Detection, `tune_page_detector.py`). A second set of weights tuned on the development
photos was also evaluated (see [Measurements](#page-detection)); it gave the same model accuracy and was not adopted.
The border-text veto from the same work was adopted. The surface veto and the generator for pages cut by the frame
are by Deniz Karhan, the screen window, texture generator and spill refit by Javad Ibrahimli; all were developed on
the development photos and the 2,000 phase 2 photos.

## Fallback view

About one photo in six has no detectable page: a screen photo, a page filling the frame, a strongly bent sheet.
Rectification then leaves the photo unchanged, but the orientation step still needs a clean view of the text.
`fallback_view` builds one for the orientation decision only; the model always receives the photo itself.

1. The grey image is closed with a large structuring element, which removes the print and keeps the paper. Otsu's
   threshold on this background gives the brightest large region.
2. If that region fills its minimum-area rectangle by more than 60%, the photo is rotated by the rectangle angle
   and cropped to the region. Otherwise it is cropped to the block of text (dilated character boxes).
3. A projection-profile search over small angles, along both axes, removes the remaining skew.
4. A dark page (median grey value below 100) is inverted.

The view is used only if it keeps at least half of the characters of the photo.

## Orientation

### Text evidence

The image is scaled to 1,300 pixels on its longer side and binarised with Sauvola's method (window 41, k = 0.15).
Long horizontal and vertical runs, found by morphological opening, are removed as ruling lines. The remaining
connected components are filtered by size and aspect ratio to character-sized marks. When the median character is
shorter than 7 pixels, the analysis resolution is raised in proportion, up to 2,600 pixels.

**Paper filter.** On a detected paper page (not a screen), a mark counts only if it sits on a bright background: the
grey image is closed with a square of 1/40 of the short side, which removes the print, and the closed value under the
mark must reach 0.65 of its 95th percentile. Wood grain, fabric and shadows beside a page produce many
character-sized marks with random shapes; this removes them before any cue or vote.

### Cues

**Text axis.** Characters group into lines only along the true text axis. Each character keeps at most two nearest
neighbours that are aligned with it; the ratio of vertical to horizontal alignments, together with the projection
energy of the character mask along rows and columns, indicates whether the text runs vertically. The axis
evidence never decides the direction on its own.

**Glyph baselines.** Latin letters and digits stand on a common baseline: their bottoms line up, while ascenders,
capitals and digits make the top edge of a line ragged. For each character, the neighbours on the same line are the
components that overlap it vertically by at least half and lie within four character heights. The score
`(top scatter - bottom scatter) / (top scatter + bottom scatter)` is positive for upright text.

**Decimal points.** A point or comma between two characters sits at the bottom of the line; after a half turn it
sits at the top. A mark is a component of 0.12 to 0.5 character heights with a character on each side and nothing
directly above or below it. Its position in the line, above 0.65 or below 0.35, is one vote for upright or upside
down.

**Bar anchoring.** In a bar chart every bar starts at the same baseline. Saturated, rectangular colour regions are
taken as bars; the anchored end has a small spread and the free end a large one (median absolute deviation of the
end coordinates).

### Character-shape vote

Many characters look different when turned: `7`, `L`, `P`, `4`, `%`. Each character is padded to a square and
described by a HOG descriptor of its 16 x 16 version (324 values), its 8 x 8 grey patch (64 values) and three
size ratios, 391 values in total. A multinomial logistic regression gives the probability of each of the four
quarter turns. Its training data are synthetic: 600 pages of chart and table vocabulary (words, years, percentages,
amounts) rendered in 17 fonts, blurred, with noise and JPEG compression; 85% of the pages are further degraded like a
phone photo (see [Orientation, retrained character shapes](#orientation-retrained-character-shapes)), and every page is
turned four times (`train_charshape.py`). On 60 held-out synthetic pages, degraded the same way, it classifies 53.7% of
single characters correctly (chance 25%); on the real development photos 43.9%. Components elongated more than
2.5 : 1 or smaller than 5 pixels are skipped, in training and on a photo, and the log-probabilities of up to 1,500
characters are summed, each clipped at log 0.03 so that no single character dominates.

### Decision

The cues are computed on the image as it stands and turned by 90 degrees. Two logistic regressions combine them:

| Model | Features | Output |
|:---|:---|:---|
| Axis | Difference between the two orientations in characters on shared lines, glyph-score strength, decimal votes, vote margin and component count; neighbour-alignment ratio; projection-energy ratio; axis-hint flag; axis margin of the character vote; median glyph aspect ratio (10) | p(text runs vertically) |
| Direction | Glyph score weighted by its support; decimal votes, normalised and signed log; bar score; direction margin of the character vote, raw and clipped (6) | p(upright \| axis), shared by both axes |

The probability of each quarter turn is the product of the two. When the best of the four stays below 0.75 and at
least 20 characters voted, the same evidence is computed a second time on the view turned by 90 degrees and at
another scale (1.6 times larger, or 0.8 times when the view is already large): binarisation, component splits and the
roles of the two axes change, and the second distribution, mapped back to the original angles, is averaged with the
first (second view, from Deniz Karhan's orientation work). The photo is turned by the most probable quarter turn
only if its probability is at least 0.5 and at least 10 characters voted. The 18 parameters are fitted on the 378
development photos with a known orientation (296 registered, 82 labelled by keypoint angle votes, see
[Orientation, phase 2](#orientation-phase-2)), each turned four times, with the evidence computed as at run time,
paper filter included (`angle_labels.py`, `train_fusion.py`); the script also reports a 5-fold cross-validation
grouped by question. Until the character shapes were retrained, the decision used 0.6 and parameters fitted on the
registered development photos only, before the phase 2 page detection.

## Reference geometry without hand labels

ChartQA and TableVQA photos are pictures of known digital images. `match_clean.py` matches SIFT features between the
photo and its digital original (Lowe's ratio test, 0.75) and fits a homography with MAGSAC, accepted with at least
30 inliers and a convex, non-degenerate quadrilateral. This gives, for every accepted photo, the position of the
printed content and the quarter turn that makes the photo upright.

| Subset | Photos | Registered | Not upright (of registered) |
|:---|:---:|:---:|:---:|
| Development | 400 | 296 (74.0%) | 55% |
| Held-out | 2,000 | 1,496 (74.8%) | 55% |
| Full benchmark | 16,000 | 12,381 (77.4%) | |

Registration fails mostly on `vwtq_syn`, whose photos do not match the released digital tables, and on strongly
crumpled pages. Measurements against this reference cover the registered photos only.

## Measurements

### Orientation on real photos

Photos as captured, after `rectify`. *Final upright* is the share of photos that are upright after the step: upright
photos left alone plus turned photos turned correctly.

| Set | Method | Final upright | Turned photos fixed | Turned photos turned wrongly | Upright photos turned |
|:---|:---|:---:|:---:|:---:|:---:|
| Development, 296 | first version | 84.8 | 73.6 | 2.5 | 1.5 |
| Development, 296 | revised rules (`orient_rules`) | 84.5 | 73.0 | 1.2 | 1.5 |
| Development, 296 | ours, 5-fold cross-validation | 95.3 | 92.6 | 1.2 | 1.5 |
| Held-out, 1,496 | first version | 78.2 | 65.5 | 3.7 | 6.4 |
| Held-out, 1,496 | revised rules (`orient_rules`) | 78.8 | 65.2 | 2.6 | 4.6 |
| Held-out, 1,496 | ours, phase 1 system | 93.6 | 90.3 | 2.8 | 2.2 |
| Held-out, 1,496 | ours, after the phase 2 page detection | 95.0 | 92.7 | 1.7 | 2.2 |
| Held-out, 1,496 | ours, with the paper filter and the second view | 96.9 | 95.5 | 1.7 | 1.3 |
| Held-out, 1,496 | ours, with the retrained character shapes | 97.1 | 96.5 | 1.8 | 2.1 |
| Full, 12,381 | first version | 79.0 | 65.4 | 4.2 | 5.3 |
| Full, 12,381 | ours, phase 1 system | 94.0 | 90.6 | 2.1 | 2.1 |
| Full, 12,381 | ours, frozen phase 3 system | 96.9 | 95.8 | 1.7 | 1.8 |
| Full, 12,381 | ours with the AI backup, phase 3 | 98.7 | 98.4 | 0.8 | 1.0 |
| Held-out, 1,496 | Tesseract (`orient_auto`) | 96.9 | 95.5 | 1.7 | 1.3 |

All values in %. The *first version* is the cascade of three cues at commit `5ce22bb`, the one behind the *first
version* columns of the accuracy tables. The *revised rules* add an axis gate and a neighbour-alignment axis hint to
it; they turn fewer upright photos but also fix fewer turned ones. The decision model was fitted on the development
photos, which are part of the full benchmark (296 of 12,381). The phase 3 rows are read from the turns recorded in
the phase 3 runs; on the 10,589 registered photos outside the development and phase 2 sets they are 96.9 and 98.6.
`eval_orientation_photos.py --subset main` reproduces the revised rules and the current system (retrained character
shapes).

### Orientation, phase 2

The registered photos are the easy ones: a crumpled sheet or a photo of a screen often cannot be registered, and
these are exactly the photos most often left turned. To measure them too, each unregistered development and phase 2
photo was compared with its digital original by the angle of matched SIFT keypoints: the most common difference of
keypoint orientations, within 20 degrees of a quarter turn, gives the turn of the photo. With at least 15 votes, 40% of
the matches and a runner-up below 35% of the winner, this label agreed with the registration on all 304 registered
photos where it applied, and it labels 445 of the 608 unregistered photos. It needs the digital original, so it is never
used at run time: it labels photos for measurement and, on the development photos only, for fitting the decision
(`angle_labels.py`). With it, 378 of the 400 development photos and 1,859 of the 2,000 phase 2 photos have a known
orientation. Share upright after correction, replayed from the logged page corners:

| Change | Development (378) | Phase 2 (1,859) | Phase 2, fixed / broken |
|:---|:---:|:---:|:---:|
| After the phase 2 page detection | 95.5 | 93.2 | |
| Paper filter | 96.8 | 94.7 | 37 / 9 |
| Bar cue in every view, not only on a detected page | 95.5 | 93.3 | 3 / 0 |
| Paper filter and bar cue | 96.8 | 94.8 | 40 / 9 |
| Second view alone | 96.6 | 93.3 | 21 / 19 |
| All three (adopted) | 97.9 | 95.3 | 48 / 9 |
| All three, plus a majority vote over nine page tiles when unsure | 97.6 | 95.2 | 50 / 13 |

The paper filter does most of the work; the second view alone fixes as many photos as it breaks, but on the filtered
evidence it adds eight. The final code, run on the photos themselves rather than replayed, gives 97.6 and 95.3 (52
photos fixed, 11 broken on phase 2). With the model, only the 72 photos whose quarter turn changed were run again:

| Accuracy | Development, official | Development, format-robust | Phase 2, official | Phase 2, format-robust |
|:---|:---:|:---:|:---:|:---:|
| After the phase 2 page detection | 78.3 | 84.3 | 68.6 | 75.7 |
| All three (adopted) | 78.3 (2 fixed, 2 broken) | 83.8 (0 fixed, 2 broken) | 69.4 (19 fixed, 3 broken) | 76.8 (25 fixed, 3 broken) |
| Paper filter and bar cue only | 77.8 | 83.8 | 69.1 | 76.5 |

On phase 2 the gain is significant (McNemar p < 0.001). On the development photos the official score is unchanged and
the format-robust score loses two photos, one upright table turned upside down and one sideways chart turned the other
wrong way; without the second view two other development photos are lost instead.

### Orientation, retrained character shapes

Of the 87 phase 2 photos with a known orientation that were still not upright, the character vote alone pointed to a
wrong turn on 70; on the development photos on all 9. Refitting only the 18 decision parameters, on the 378 labelled
development photos and with the paper filter applied as at run time, did not help: 1,771 instead of 1,772 of the 1,859
phase 2 photos upright. The weak part was the character classifier, trained on clean synthetic text: on the real
development photos it labels only 43.6% of single characters correctly (chance 25%).

The classifier is now trained on synthetic pages of which 85% are degraded like a phone photo: perspective (corners
moved by up to 8%), a smooth curl (displacement up to 10 pixels), shading (a smooth brightness field between 0.45 and
1.15), Gaussian or motion blur, downscaling to 30-90% of the size, noise and JPEG quality 30-90. The degradations and
their strength were chosen on the development photos only; blur and low resolution matter most, perspective and curl
the least.

| Character classifier | Single characters right, development | Vote alone right, development (378) | Vote alone right, phase 2 (1,859) |
|:---|:---:|:---:|:---:|
| Clean synthetic text (before) | 43.6 | 332 | 1,601 |
| Degraded synthetic text (adopted) | 43.9 | 359 | 1,724 |

Single characters are hardly more often right, but the summed vote of a photo is right far more often. The decision
was then refitted with the new vote. In the 5-fold cross-validation several settings tied (368 of 378); regularisation
C = 3 with the turning threshold 0.5 was adopted.

| Share upright | Development (378) | Phase 2 (1,859) | Phase 2, fixed / broken |
|:---|:---:|:---:|:---:|
| Before | 97.6 | 95.3 | |
| Retrained character shapes and decision | 97.4 | 96.1 | 29 / 15 |
| With the AI backup, before and after | 98.9 | 98.2 | |

With the model, only the photos whose model input changed were run again (5 and 29 for the classical system, 2 and 15
with the AI backup):

| Accuracy | Development, official | Development, format-robust | Phase 2, official | Phase 2, format-robust |
|:---|:---:|:---:|:---:|:---:|
| Before | 78.3 | 83.8 | 69.35 | 76.8 |
| Retrained character shapes and decision | 78.8 (2 fixed, 0 broken) | 84.3 (2 fixed, 0 broken) | 69.40 (7 fixed, 6 broken) | 77.0 (11 fixed, 7 broken) |
| With the AI backup, before | 79.0 | 84.5 | 70.30 | 77.75 |
| With the AI backup, after | 79.0 | 84.5 | 70.35 | 77.70 |

The orientation gain is clear, the accuracy gain is small and not significant on phase 2 (95% CI of the corrected
format-robust score -0.3 to +0.7 points). It also turns more upright photos by mistake: 14 instead of 9 of the 1,496
registered phase 2 photos. The AI backup had already turned 26 of the 29 newly fixed photos upright, so it hardly changes. The
earlier runs are kept as `v4_rectify+orient` and `v4_rectify_ai+orient_ensemble`.

### Page detection

150 held-out photos of the Roboflow
[Paper Corner Detection](https://universe.roboflow.com/yolov8-paper/paper-corner-detection-axcjx/dataset/2)
labels (public domain; documents held in front of varied backgrounds):

| Accepted | Correct (IoU >= 0.9) | Wrong, of accepted (IoU < 0.8) | Median corner error |
|:---:|:---:|:---:|:---:|
| 72.7% | 36.7% of all photos | 35.8% | 2.2% of the diagonal |

Most wrong detections are too large: the detector follows an edge in the background and the true page lies inside.

Against the registered content boundary of WildDoc photos (`eval_content_corners.py`), weights tuned on the
development photos found slightly fewer wrong quadrilaterals (main: 381 of 1,206 accepted against 450 of 1,267)
while accepting fewer pages (1,538 against 1,642 of 2,000). With the model in the loop the two settings were
equal on the development photos (official metric 305 and 307 of 400 correct answers, format-robust 333 and 332,
orientation 95.3% for both), so the settings tuned outside WildDoc were kept. The border-text veto alone rejects 7 of
the 400 development pages and 22 of the 2,000 phase 2 pages; on the development photos it corrected 3 answers and
changed no correct answer.

Phase 2 added the screen window, the texture generator, pages cut by the frame, the spill refit and the surface veto.
Photos whose page changed, and the answers this fixed or broke (official metric, same frozen model):

| Change | Development photos | Fixed / broken | Phase 2 photos | Fixed / broken |
|:---|:---:|:---:|:---:|:---:|
| Screen window | 12 | 0 / 0 | 51 | 8 / 0 |
| Texture (paper on a light table) | 33 | 1 / 0 | 158 | 18 / 5 |
| Page cut by the frame | 12 | 0 / 0 | 40 | 6 / 2 |
| Accepted page moved by the spill refit or the surface veto | 41 | 2 / 0 | 161 | 12 / 1 |
| All | 98 | 3 / 0 | 410 | 44 / 8 |

A page is now found on 373 of the 400 development photos (316 before) and on 1,868 of the 2,000 phase 2 photos
(1,620 before). Accuracy goes from 77.5 to 78.3 on the development photos and from 66.8 to 68.6 on the phase 2
photos (McNemar p < 0.001). Only photos whose page or quarter turn changed were run through the model again; all
others have identical model input and keep their answer (`reused.json` in each run folder).

### AI backup

`rectify_ai` runs the classical detector first. Only when it finds no page, the DocAligner corner model
(DocsaidLab, Apache-2.0, `fastvit_sa24` heatmap regression, run with OpenCV's DNN module) proposes four corners; a
non-convex quadrilateral or one smaller than 5% of the image is discarded, and the photo then stays as it is.
`orient_ai` runs the classical decision first. Only when the most probable quarter turn stays below the threshold, the
Tesseract orientation (OSD, then the four-rotation readability of the LSTM reader) decides.

`orient_ensemble` (the AI backup since phase 2, designed by Deniz Karhan) also runs the classical decision first. When
its probability is below 0.9, or below 0.95 when no page was found, and at least 20 characters voted, the PP-LCNet
document-orientation classifier (PaddlePaddle, `PP-LCNet_x1_0_doc_ori`, Apache-2.0, run with ONNX Runtime on the CPU)
looks at the image. It first classifies nine square tiles of 35% of the short side on a 3 x 3 grid, which keeps small
print legible, and accepts a turn that at least six tiles choose with a mean score of at least 0.65. Otherwise it
classifies a centre crop and a thumbnail of the whole page, each in all four orientations with the probe turn undone,
and accepts a turn on which both agree with a score of at least 0.6. Only if neither succeeds does Tesseract decide,
and if it abstains the classical decision stands. The model file is checked against its SHA-256 digest.

| Phase 2 photos (2,000) | Classical | + page backup | + Tesseract | + PP-LCNet, then Tesseract (adopted) |
|:---|:---:|:---:|:---:|:---:|
| Registered photos upright after correction (1,496) | 96.9 | | 97.9 | 98.7 |
| Of these, photos where the classical detector finds no page (69) | 84.1 | | 89.9 | 91.3 |
| Accuracy, official | 69.4 | 69.5 | 70.2 | 70.3 |
| Accuracy, format-robust | 76.8 | 76.9 | 77.6 | 77.8 |

This table is the system before the character shapes were retrained. With the retrained classifier the classical
setup reaches 97.1 / 69.4 / 77.0 and the adopted backup 98.8 / 70.35 / 77.7 (registered photos upright, official,
format-robust).

On the 1,859 phase 2 photos with a known orientation (see [Orientation, phase 2](#orientation-phase-2)) the share upright
rises from 97.0 with Tesseract to 98.2 with PP-LCNet; on the development photos from 98.1 to 98.9, and the official
score from 78.3 to 79.0. Against the Tesseract backup the model accuracy changes little (phase 2: 3 answers fixed,
1 broken), because most of the additional photos turned upright were answered the same way before. PP-LCNet decides
on 200 of the 2,000 photos and Tesseract on 67.

The classical detector finds no page on 132 of the 2,000 photos (380 at the end of phase 1); the corner model finds
one on 32 of them. At the end of phase 1 the backups added 1.9 points; on the phase 2 system they add 1.0. Both
backups were developed on the development photos and the 2,000 phase 2 photos; the convexity and area check was added
after a degenerate quadrilateral on a phase 2 photo.

### Perfect geometry

`oracle_warp.py` warps each registered development photo onto its digital original using the SIFT matches, once
with the homography and once with an added thin-plate spline that also removes page curvature. Format-robust
accuracy on the 296 registered development photos, with the first version of the orientation:

| Input | Accuracy |
|:---|:---:|
| Raw photo | 72.0 |
| `rectify+orient`, first version | 84.8 |
| Perfect quarter turn, no page correction | 85.1 |
| Perfect homography | 87.5 |
| Perfect homography and curvature | 87.5 |
| Digital original | 90.0 |

Removing page curvature adds nothing over a homography, so a learned dewarping model would not help on these
photos; the last points to the digital original are photo quality, not geometry.

### The full scan pipeline

Deskew, background whitening, boundary flattening, denoising, illumination correction and sharpening on top of the
same geometry and orientation (`scan`) give 76.8 on the development photos against 78.5 without them, so they are
not part of the evaluated system.

### Phase 3, full benchmark

The frozen system ran once on all 16,000 photos. Official accuracy per subset:

| Subset | Photos | Raw photo | Ours | Ours + AI backup | Digital image |
|:---|:---:|:---:|:---:|:---:|:---:|
| ChartQA augmented | 5,004 | 66.8 | 83.4 | 84.3 | 94.5 |
| ChartQA human | 4,996 | 49.5 | 59.3 | 59.7 | 76.0 |
| TableVQA fintabnetqa | 1,000 | 65.2 | 77.0 | 77.7 | 97.2 |
| TableVQA vtabfact | 1,000 | 69.8 | 74.3 | 74.4 | 78.0 |
| TableVQA vwtq | 3,000 | 42.3 | 52.7 | 53.4 | 59.1 |
| TableVQA vwtq_syn | 1,000 | 48.2 | 59.1 | 60.4 | 68.8 |

As in phase 2, a photo whose model input is identical to an earlier run keeps that run's answer: the 2,400
development and phase 2 photos come from the phase 2 runs, and the AI backup keeps the classical answer on the 12,974
photos where it gives the same page and the same turn, so 626 photos were run with it. The digital images of the 600
development and phase 2 questions come from their earlier runs, with the same model, prompt code and pixel limits. `reused.json` in each run folder
lists the sources. Twenty photos asked again gave the same answers.

One photo of the full benchmark has so many small components that the punctuation cue needed more than 20 GB of
memory. The cue now scores the marks in blocks; the votes are identical (checked on 240 photos at five settings).

### After phase 3

Upper bounds on the 12,381 registered photos (official / format-robust): ours 69.1 / 75.3, AI backup 69.5 / 75.7, our
page with the registered quarter turn applied after `rectify` 69.7 / 75.9, the photo warped onto the digital image with
the registration homography (`oracle_warp.py`, then `run_eval.py --image-dir`) 68.1 / 74.2, digital image 79.2 / 80.6.

`angle_labels.py --subset full` labels 2,843 of the 3,619 unregistered photos. Of these, 92.8% end up upright with
the classical system and 97.0% with the AI backup, against 96.9% and 98.7% of the registered photos; crumpled sheets
are the weak spot of the orientation step.

The content cut off by our page is measured against the registered content quadrilateral. On crumpled sheets this
measure overstates the cut, because a homography cannot follow the paper; on the registrations that fit well (warp
correlation at least 0.8) the photos with more than 3% of the content cut off lose 0.3 points of the 16,000.

## Development and evaluation discipline

- Phase 1: thresholds and weights are chosen on the 400 development photos (`configs/subset_dev.json`, no question
  shared with the other subsets), on synthetic text and on hand-labelled corners outside WildDoc.
- Phase 2: the 2,000 photos were measured once with the frozen phase 1 system and are now the working set. Every
  change is also checked on the development photos and must not make them worse. The one exception so far is listed
  in [Orientation, phase 2](#orientation-phase-2): two of the 400 photos in the format-robust score.
- Phase 3: the frozen system ran once on all 16,000 photos. All 16,000 are reported for the comparison with the
  paper, and the 13,600 photos outside the development and phase 2 sets separately.
- Phase 4: the 13,600 photos are split by question group and stratum (`configs/subset_phase4_dev.json`,
  `configs/subset_phase4_test.json`). Fixes after phase 3 are developed on the 400, the 2,000 and the 6,832 photos of
  `phase4_dev`, which also holds the 9 question groups inspected by eye before the split. The 6,768 photos of
  `phase4_test` are measured once with the frozen phase 4 system; the phase 3 results stay as they are. The photo lists
  of the open issues are in `results/followup/` and contain development photos only.
- Official scores are computed on the data as released. Benchmark errors are corrected only where stated, from
  `data/benchmark_corrections.csv`.

## Commands

```bash
python scripts/make_subset.py configs/subset_dev.json
python scripts/match_clean.py --subset dev
python scripts/train_charshape.py
python scripts/angle_labels.py --subset dev
python scripts/train_fusion.py
python scripts/eval_orientation_photos.py --subset main
python scripts/error_table.py --subset main
python scripts/get_docaligner.py
python scripts/get_orientation_model.py
python scripts/run_eval.py --subset main --pipeline rectify_ai+orient_ensemble
python scripts/run_eval.py --subset full --pipeline rectify+orient
python scripts/run_eval.py --subset full --pipeline rectify_ai+orient_ensemble
python scripts/run_eval.py --subset full --pipeline raw --source clean
python scripts/compare.py --subset full --runs rectify+orient rectify_ai+orient_ensemble
python scripts/error_table.py --subset full
python scripts/plot_progress.py --subset full
python scripts/eval_orientation.py --subset dev --photos rectify
python scripts/eval_corners.py --data "<Roboflow export>" --split valid test
python scripts/eval_content_corners.py --subset main
python scripts/run_eval.py --subset dev --pipeline rectify+orient
python scripts/accuracy_by_rotation.py --subset dev --runs raw rectify+orient
python scripts/oracle_warp.py --subset dev
python scripts/run_eval.py --subset dev --pipeline raw --image-dir data/oracle/dev/tps --tag _oracle_tps
python scripts/scan_demo.py --input data/images --limit 40
```

`scan_demo.py` writes every intermediate stage of the full scan pipeline and an `index.html` to browse them. Its
outputs are derived from WildDoc photos and stay in `results/`, which git ignores for images.
