# Development history and further measurements

This page collects what the [README](../README.md) leaves out: how the system was developed and evaluated, the
intermediate results, the ideas that did not help, the problems found in the benchmark, an optional correction for
single difficult photos, and the open problems. Method details are in [preprocessing.md](preprocessing.md).

## Contents

[Evaluation protocol](#evaluation-protocol) &middot; [Phases 1 and 2](#phases-1-and-2) &middot;
[Orientation](#orientation) &middot; [Where the remaining loss comes from](#where-the-remaining-loss-comes-from) &middot;
[What did not help](#what-did-not-help) &middot; [Benchmark issues](#benchmark-issues) &middot;
[Single-photo correction](#single-photo-correction) &middot; [Open problems](#open-problems)

## Evaluation protocol

The model stays frozen, so every change in accuracy is caused by the image. Every comparison is paired: all variants
see the same photos. The system was developed and frozen in phases, each measured on photos the previous phase never
used.

| Phase | Photos | Role |
|:---|:---:|:---|
| 1 | 400 development photos | Every method, threshold and weight was developed here, together with synthetic text and page-corner labels outside WildDoc |
| 2 | 2,000 photos | Untouched until phase 1 was frozen; measured once, then the working set for the remaining problems |
| 3 | all 16,000 ChartQA and TableVQA photos | The frozen system, run once; reported on all photos and separately on the 13,600 outside phases 1 and 2 |
| Generalisation | 4,000 DocVQA photos; Qwen3.5-9B, InternVL3.5-8B | The frozen system, unchanged, on a task and on two models never used in development, one of them from another model family |
| 4 | 6,832 + 6,768 photos | The 13,600 photos outside phases 1 and 2, split by question group: fixes for the remaining errors are developed on the first half and measured once on the second, which has not been looked at |

## Phases 1 and 2

<div align="center">

| Development photos (400) | Raw photo | First version | End of phase 1 | **Final** | Final + AI backup | Digital image |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| ChartQA, official | 58.8 | 73.3 | 76.7 | **77.1** | 77.9 | 88.3 |
| TableVQA, official | 68.8 | 76.3 | 78.8 | **81.3** | 80.6 | 82.5 |
| Both, official | 62.8 | 74.5 | 77.5 | **78.8** | 79.0 | 86.0 |
| Both, format-robust | 68.3 | 81.0 | 83.5 | **84.3** | 84.5 | 87.0 |

| Phase 2 photos (2,000) | Raw photo | First version | End of phase 1 | **Final** | Final + AI backup | Digital image |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| ChartQA, official | 56.1 | 67.3 | 70.2 | **73.1** | 74.1 | 88.3 |
| TableVQA, official | 55.5 | 59.4 | 61.6 | **63.9** | 64.8 | 77.5 |
| Both, official | 55.9 | 64.2 | 66.8 | **69.4** | 70.4 | 84.0 |
| Both, format-robust | 62.9 | 71.6 | 74.0 | **77.0** | 77.7 | 86.0 |

</div>

*First version* is the same pipeline with the earlier rule-based orientation, three cues tried in a fixed order
(commit `5ce22bb`). *End of phase 1* is the frozen phase 1 system, measured once on the 2,000 photos before they were
used for anything else: it added +10.9 points (95% CI 8.6 to 13.3). Phase 2 then worked on these photos, first on
page detection, then on orientation and finally on the character-shape classifier, and the classical preprocessing
now adds +13.5 points (95% CI 11.1 to 16.1, McNemar p < 0.001). Because the photos became the working set, this
number is optimistic; the unbiased result comes from phase 3. On the development photos the phase 2 changes raise
the official score from 77.5 to 78.8. The AI backup adds about one point on the 2,000 photos (21 answers fixed,
2 broken). The **format-robust** score additionally accepts a ChartQA answer whose only error is a trailing `%` or a
thousands separator (`62%`, `18 762.59`, `18,762.59`), which the official metric reads as a different number.

The charts below add one step at a time. They use the format-robust score with the
[benchmark issues](#benchmark-issues) corrected, identically for every bar and for the goal, the model's accuracy on
the digital original. The development photos are where the system was built, so their chart is optimistic. On the
full-benchmark chart the corrections cover only the audited photos.

<p align="center"><img src="assets/progress.svg" width="860" alt="Development photos: raw 69.8, orientation 74.8, page and perspective 79.1, decimal points 80.9, bar cue 82.6, new orientation 85.1, phase 2 85.4, character shapes 85.9, AI backup 86.1, goal 85.9 for the digital original."></p>

<p align="center"><img src="assets/progress_heldout.svg" width="860" alt="Phase 2, 2,000 photos: raw 64.6, first version 73.8, new orientation 76.2, page detection 78.0, orientation fixes 79.1, character shapes 79.3, AI backup 80.0, goal 86.8 for the digital original."></p>

<p align="center"><img src="assets/progress_full.svg" width="860" alt="Full benchmark, 15,964 photos: raw 62.8, frozen classical system 74.0, AI backup 74.6, goal 81.1 for the digital original."></p>

## Orientation

| Photos as captured, share upright after correction | Photos | First version | **Final** | Final + AI backup |
|:---|:---:|:---:|:---:|:---:|
| Development, phase 1 system (5-fold cross-validation by question) | 296 | 84.8 | **95.3** | |
| Phase 2 | 1,496 | 78.2 | **97.1** | 98.8 |
| Full benchmark, phase 1 system | 12,381 | 79.0 | 94.0 | |
| Full benchmark, frozen phase 3 system | 12,381 | 79.0 | **96.9** | 98.7 |

On the 1,496 phase 2 photos the share rose from 93.6 with the phase 1 system to 95.0 with the new page detection,
96.9 with the paper filter and the second view, the same as asking Tesseract for the orientation (96.9), and 97.1 with
the character-shape classifier retrained on degraded text. The retraining helps most on photos that cannot be
registered, such as crumpled sheets: counting also the 363 unregistered photos whose turn is known from keypoint angle
votes, 96.1% of 1,859 phase 2 photos end up upright, against 95.3% before (98.2% with the AI backup). On the 10,589
registered photos outside the development and phase 2 sets the share is 96.9% (98.6% with the AI backup).

## Where the remaining loss comes from

Photos answered correctly on the digital image but wrongly after correction, with the AI backup. Every one is listed
with its cause in [`results/main/errors.csv`](../results/main/errors.csv) and
[`results/full/errors.csv`](../results/full/errors.csv).

| Cause | Points, 2,000 photos | Points, 16,000 photos |
|:---|:---:|:---:|
| Photo could not be registered to its digital image (crumpled sheets, screens, tables that differ from the release) | 2.8 | 3.2 |
| Page and orientation right, the model still answers wrongly | 4.6 | 4.9 |
| Photo still not upright | 0.4 | 0.5 |
| Upright, but no page found | 0.2 | 0.4 |
| Benchmark error (on 16,000 photos only the audited ones) | 1.6 | 0.2 |

The failing photos are no blurrier and show no more glare than the correct ones. The released photos are about 1.5
megapixels, so detail lost in capture cannot be recovered by any preprocessing. Part of the first row is orientation
after all: keypoint angle votes give the quarter turn of 2,843 of the 3,619 photos that cannot be registered, and 7.2%
of them stay sideways or upside down (3.0% with the AI backup), against 3.1% of the registered photos; this costs 0.3
of the 3.2 points.

## What did not help

| Idea | Outcome |
|:---|:---|
| Photometric cleanup (denoising, illumination correction, sharpening, background whitening) | Lowered development accuracy from 78.5 to 76.8 |
| Curved-page flattening with a thin-plate spline | Same accuracy as the plain homography (87.5 with perfect registration) |
| Upscaling photos with small text before the model | No gain on the development photos |
| A majority vote over the answers for the raw, corrected and AI-corrected photo | Lower than the best single input (2,000 photos: 67.3 against 68.8) |
| A lower turning threshold when no page is found | No net change on the 2,000 photos |
| The largest quadrilateral inside the convex hull as an extra page candidate | No gain |
| Straightening bent table rows | Introduced artifacts |
| A gate that skips the geometry step when it may hurt | Did not generalise from the development photos |
| Chart-title position as an orientation cue | Correct direction in only 36-47% of the cases |
| Orientation votes in nine overlapping page tiles, majority over the tiles | No gain on the development photos; more photos turned wrongly on the 2,000 |
| A turning threshold of 0.55 instead of 0.6 on top of the phase 2 orientation | No gain on the development photos |
| Refitting the 18-parameter decision on more labelled photos | No change on the 2,000 photos (1,771 against 1,772 of 1,859 upright) |
| Sharpening (unsharp mask) the blurriest fifth of the pages, after phase 3 | Lower on both sets (2,000 photos: 69.40 to 69.20; development: 78.75 to 78.25) |
| Choosing between the raw and the corrected photo by the model's own token probabilities, after phase 3 | More answers broken than fixed at every margin tried; at best unchanged |
| Upscaling small table pages to 2.4 megapixels (Lanczos), after phase 3 | TableVQA +1.6 on the 2,000 photos, but not on the 13,600 photos: +0.16 overall (p = 0.21) |
| Widening the page quadrilateral by 4% to keep the page border, after phase 3 | Lower on both sets (2,000 photos: 69.40 to 69.05); the harmful crops are large ones along a fold |

## Benchmark issues

While analysing the remaining errors we found problems in the released benchmark. All official scores are computed on
the data exactly as released; corrections are applied only where stated, and every one is listed with its evidence in
[`data/benchmark_corrections.csv`](../data/benchmark_corrections.csv).

| Issue | Where | Effect |
|:---|:---|:---|
| The third ChartQA capture is a byte-identical copy of the first | all 2,500 ChartQA questions | ChartQA has three distinct photos per question, not four |
| Wrong gold label | 8 questions so far (for example TableVQA vtabfact 464, ChartQA augmented 1390, TableVQA vwtq 1299) | The image clearly shows another answer |
| Photo of a different document | 36 photos so far (for example ChartQA augmented 1666 captures 1-3; ChartQA human 55, all four captures, which show the chart of question 48; TableVQA fintabnetqa 203, all four captures, which show the table of question 110) | The question cannot be answered from these photos |
| Thousands separators in TableVQA | for example vwtq 1136 | The scorer reads `18,690` as text, so the correct `18690` counts as wrong |

The audit looked at the questions the model gets wrong even on the digital image, at photos answered differently from
the other photos of the same question, and at the photos that could not be registered, in the 400 development and the
2,000 phase 2 photos. Every photo of a different document was checked by eye next to its digital image. The rest of
the benchmark has not been checked.

## Single-photo correction

Use [`single_photo`](../bbl/preprocess/single_photo.py) on one RGB photo when folds, shadows or curved table rows make
the standard crop unreliable. The evaluated pipelines stay unchanged. Like the AI backup it is not part of the
classical system, because its checks ask the Tesseract OCR engine.

```python
from bbl.preprocess import apply_pipeline

corrected, report = apply_pipeline(rgb, "single_photo")
```

The method keeps the reading direction fixed while it checks the crop. If print continues beyond a suspected fold, it
can expand one edge or keep the full frame. For curved tables, it follows at least four lines and samples the original
photo once through the combined perspective and curvature map. It keeps the result only if the same lines become
straighter and OCR finds more high-confidence words without losing character support. For uncertain rotations, it
checks the common baseline of chart bars and can compare OCR readability at four quarter turns. Install Tesseract with
English language data and put `tesseract` on your `PATH` to enable OCR; without it, the geometric checks still run and
the table mesh is skipped.

| Before · `rectify+orient` | After · `single_photo` |
|:---:|:---:|
| ![Upside-down blue bars on a crumpled page in shadow](assets/single-photo/chart-before.jpg) | ![Upright bars with the year labels below the chart](assets/single-photo/chart-after.jpg) |
| **Inverted chart** · The year labels are above the bars. | The common baseline supports a 180° turn. |
| ![Crop ending at a fold just after the acquisition dates](assets/single-photo/fold-before.jpg) | ![Full table with the consideration and segment columns visible](assets/single-photo/fold-after.jpg) |
| **Missing columns** · A crease was mistaken for the right edge. | Keeping the full frame restores the *Consideration* and *Segment* columns. |
| ![Curved football statistics table with bowed rows](assets/single-photo/table-before.jpg) | ![Same table after the mesh straightens the rows](assets/single-photo/table-after.jpg) |
| **Curved table** · The rows dip near the center. | The mesh reduces the bend while retaining the original text. |

<sub>Downscaled development examples from WildDoc (academic use), in order: Statista via ChartQA (augmented 1301,
capture 1), a financial filing via FinTabNet / TableVQA (89, capture 2), and a Wikipedia table via TabFact / TableVQA
(314, capture 1). The two columns show actual pipeline outputs.</sub>

On 35 distinct development photos selected for difficult or changed cases, the number with correct orientation rose
from 20 to 35; these examples were used during development, and the comparison measures orientation only. On the 2,000
phase 2 photos, `single_photo` answered 70.15% of the photos correctly, against 69.55% for `rectify+orient` (14
answers fixed, 2 broken). These are per-photo shares; the official score averages the four TableVQA subsets, which
gives 69.4 for `rectify+orient` on the same photos.

## Open problems

Each has its photo list in [`results/followup/`](../results/followup/) and is to be worked on with the phase 4
development half only:

- [#18](https://github.com/javadibrahimli/fix-the-photo/issues/18) Orientation of crumpled sheets and unregistered
  photos, which stay sideways or upside down twice as often.
- [#19](https://github.com/javadibrahimli/fix-the-photo/issues/19) Page detection: a side along a fold cuts off
  columns or axis labels.
- [#20](https://github.com/javadibrahimli/fix-the-photo/issues/20) A learned dewarping model for crumpled and bent
  sheets, inside the AI backup.
- [#21](https://github.com/javadibrahimli/fix-the-photo/issues/21) An audit of the 13,600 photos outside phases 1
  and 2 for benchmark errors.
