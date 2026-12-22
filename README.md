<div align="center">

# Fix the Photo, Not the Model

**Classical image processing that lets a frozen vision-language model read phone photos of charts and tables**

Javad Ibrahimli &nbsp;&middot;&nbsp; Deniz Karhan

*Advanced Topics in Image Analysis* (CRN 13500) &nbsp;&middot;&nbsp; Fall 2026-2027 &nbsp;&middot;&nbsp; Instructor: Assoc. Prof. Dr. Volkan Müjdat Tiryaki

<a href="https://arxiv.org/abs/2505.11015"><img src="https://img.shields.io/badge/WildDoc-EMNLP%202025-B31B1B?style=flat&logo=arxiv&logoColor=white" alt="WildDoc paper, EMNLP 2025"></a>
<a href="https://huggingface.co/datasets/ByteDance/WildDoc"><img src="https://img.shields.io/badge/dataset-WildDoc-FFD21E?style=flat&logo=huggingface&logoColor=black" alt="WildDoc dataset on Hugging Face"></a>
<a href="https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct"><img src="https://img.shields.io/badge/model-Qwen2.5--VL--7B%20(frozen)-615CED?style=flat&logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAACcAAAAoCAYAAAB99ePgAAAHLElEQVR42q2Ya4yUVxnHf88578yyCwvsQpcCESwQy6UsS9mFli%2BjTWtIaiNq1hpNrDatSeMHjY2aNG1aEtNEqEabqNVoTPxidVSSxqRemtiNiUhk3AWkarlUgglQiLAXht2Z9z1%2FP8w7y95mZ6bsmZz5NOfMc%2Fv%2Fn%2F9zjKaXHEBHL2snyrwaAnsAB8iMce945caQPS3kwRJuY7mmT%2FRjYGG8xCvBsRcBYICTaE2Mr7T36NNgCf3yt2OcNWeYPHlLlu%2FUIxPiNcXEGNGUXwQMEBfbWtn6v1aKjGFsIMx7bx6BhdswTgbY1n6id%2F7NccHdCM2KvogtIvLGc2OD9o3mymW6gVHDZ3N4Biw%2B%2F7a%2BKMdmYhIMP0cunAKS8Vh7t45PxBiWJn8OiyIPmSxvDR%2BzczMNtGZAsOp%2BVo7c4F%2BCZQire941XFdFbzw2NmS%2FqpZO44BIQTBW5IAcHQRCA46JpM4nkCghlmhLAj9c06cV5AnVYLhGQbCsTz1BPEFCmDOdcwXF8PNu8BgRgViOzpESz4GpEoxp3suRm2HsAIF%2BjLwlbd06HBz7mY3QhVgCMGOiPcu2d9P6i24h0QIDc0A%2BLydkbXAPAWHvgRsbibIIeBa5LJuBc%2FRjUWqYOnr1vgAPRsYiQLFRVsKbIwU7a8Bi05uJsSlFqVvwyDkMcS0kFFLuCwayzt1suTnBAI6V00AvRiLHvtFBO3Ln%2FVo%2FfIOTEq1prdoCRq1sERkTXyset0PVOneG6eY435WxUjETiokVEyuhJFgaB76Xyym6dMTOe89ByxAhTCzQFiIiQ%2BDMmtW8DHIVxIIt7dWnymV%2BrkACM1BYZXt4cmzIfrw%2Bp0VXrvNTwX5XIXC7jQgq%2FQoy3ok8nx0t2NGpRGxt3Tob4K4pDZwZvdKAS61dbLn2hg0DbHhQ65ZkWFR6LxYFLEmpKAuUYzR2jfMXC1as1v9kvlu3q6xKxKyGfzERkQ8cvHHCvs4uZShYeeEBO1tiWVu3Dgdjf8r6rkb4ZUYp49k%2BMshZcng%2BWEdpTF0H0i6Tt6TzPq1NAp8pjbMyiBBFKPIcGz5mv57VW%2B%2FYq42jYwwiFtesIZEQ4V3gcPGEfXxq%2F2tG0SzZRWcScxTHhmmsYODFC2NDdmBab73yFzvrjW%2Bbx6Ea0TA8MYmMjy3bpQ%2BRb1JI9uPAQkh4QY4NKk9hhZiyYuIk8OyKXt09o7fKtS3nJQX%2Bi8NBTQMRUCrxrf5%2BefKTEamvaPKEjl7do8AXUhLPYkTpziCQEd0sc2hqb3XkcFcGbCzjecYqLF1Le3kSEjw7Xz%2FN58EScg0IgH7MMJXKvKTUkFmlU2n%2BieCRpT16qJoZS713EmFxD0cC7CGpISRTajG4tLqLLefeYLQCGNN8iqZ9hx6Ojd8qrnkvQILDmzi5u4N7B7oq6BD9YGZqiXjaqmKnlnwMJHKsvnyVZ8BCpZ5qgCCPtm5VNhaHVBEN85VBJTOO7YXrPE7eEpvpZVu3fhEcn6S2lwKEUco4ukeHOFNJ04wBJaeIAYvbe%2FSlMnyH%2BaM2i%2FQ7W9huM6V41x7uGC2mUryWlK9LLZW77uxhxXDgn4KOhmR95e6Axzn4gZspxYtl9sqRqfa%2ButRyrx6YRS3pXSOB5%2BVYQUAN92DDEZACn7MpnmpNH53XJjidehrqyPhKAcPgRz5AX746e1ZoJnT0sm28xN%2BlydZozQgC4Kqb4qlGyjybDjBxA%2FOFT1G98%2FW3eRwskFOU4qlCHY5MSk3NKJeAwzKeb1q1n3X1asNoiVMSLU2MjQHDHFx4fwfb3hqgCBbad%2BnhOKlLHZXanVo%2BRoKjxcTxrffR5ybZOMtmHIua9NQQFsS6C8OsBrRpn1rickPUITzeIqLJ7Wkxg2yGLxd%2BZOWoqjpDQoHANRzLmzAwYDiDk53LuDCK6eJFPYVjSx3qEIZ5eDEkZAXtiOAixrOOw9cL9meQs2kct0NflXFQMWWsDmJvKeVMZHx0dNBe69qjVSM3OcV81CESPN6JPxVP2AO1VYxVG3dF0qzPkX33Gv%2BQY6Pi%2BdNiIpDB%2BcDvi8dtn4C2Hfq%2BjKdUe7YVENLU7R4uMMQmMqzlFkd2oSpn2sxXnvZd2hMn%2FMzEXVZ7ypIqKR1sb%2BHRy0ftP8v61FOa4G%2FS5Jma5G0JP7l50p6opwttrnBu2qeWjGdd5OegkwmgBYrjJGf%2BwFlLw7%2B4R6%2FG8CjzR00Go4uzbLla4NKcba%2F2E5gJ5M78ziaA0429EMmbWWKwUYFgVnMWCRbhvXjxasEuVnvvfPfP4aEFkPF8HbQeSP8yh4UBSOCwc%2FSm9TYXsToCZ1Z08PIYcgyQLOyza%2B35gFUP0TZymVOCdbNePNOJ3hufGBu03zQ6gyzMk0L6Z0t61J8Yv1Q8hSerIAj8cfyEfbiZV%2FaFeZDJWwLyN4Ys78UhcxTTWURUIP%2FXFs%2BTqkRZjd77fxh5rMSqC2AhAAAAAElFTkSuQmCC" alt="Qwen2.5-VL-7B, frozen"></a>
<a href="https://opencv.org/"><img src="https://img.shields.io/badge/preprocessing-OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white" alt="Preprocessing with OpenCV"></a>
<a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10+"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-555555?style=flat&logo=gnu&logoColor=white" alt="GPL-3.0 license"></a>

<table>
<tr>
<td align="center">
<b>Status: phases 1 to 3 are complete.</b> The frozen system has been run once on all 16,000 ChartQA and TableVQA photos of WildDoc.<br>
The course report and the presentation are in preparation.
</td>
</tr>
</table>

</div>

<br>

<p align="center">
<img src="docs/assets/answer_example.svg" width="860" alt="The same frozen Qwen2.5-VL-7B model answers a question about a bar chart. Given the raw, upside-down phone photo it answers 108.1, the value of another bar. Given the same photo after classical preprocessing (page detection, rectification, a 180 degree turn) it answers 197.1, the correct value.">
</p>

A vision-language model that answers almost every question about a digital chart fails on a phone photo of the
same printout. Fine-tuning a 7-billion-parameter model for every way a page can be photographed is expensive. This
project leaves the model untouched and fixes its input instead: classical image processing finds the page, removes
the perspective and turns the page upright before the model sees it. The preprocessing runs on an ordinary CPU and
contains no neural network. An optional AI backup steps in only where the classical steps give up.

<div align="center">

| **96.9%** | **+11.9** | **0** |
|:---:|:---:|:---:|
| of 12,381 registered benchmark photos end up upright,<br>against 79.0% with our first, rule-based version | accuracy points of Qwen2.5-VL-7B on all 16,000<br>WildDoc photos (55.8 to 67.6, official metric) | changes to the model, and no GPU<br>needed for the preprocessing |

</div>

## Contents

[The problem](#the-problem) &middot; [Method](#method) &middot; [Results](#results) &middot;
[Benchmark issues](#benchmark-issues) &middot; [What did not help](#what-did-not-help) &middot;
[Future work](#future-work) &middot; [Repository](#repository) &middot;
[Reproducing the results](#reproducing-the-results) &middot; [References](#references)

## The problem

[WildDoc](https://arxiv.org/abs/2505.11015) (EMNLP 2025) printed the test documents of ChartQA and TableVQA and
photographed each one four times under real conditions: tilted, upside down, bent, on a screen, in shadow. Humans
still answer 97.2% of the questions on these photos, so the information is visible. The models do not:

<div align="center">

| Qwen2.5-VL-7B, WildDoc paper | Digital image | Phone photo | Loss |
|:---|:---:|:---:|:---:|
| ChartQA | 87.6 | 64.8 | -22.8 |
| TableVQA | 75.9 | 57.2 | -18.7 |

<table>
<tr>
<td align="center"><img src="docs/assets/example_clean.jpg" height="190" alt="Digital chart"></td>
<td align="center"><img src="docs/assets/example_photo_a.jpg" height="190" alt="Photo of the printed chart, upside down and tilted"></td>
<td align="center"><img src="docs/assets/example_photo_b.jpg" height="190" alt="Photo of the printed chart, upside down and bent"></td>
<td align="center"><img src="docs/assets/example_photo_c.jpg" height="190" alt="Photo of the chart on a screen"></td>
</tr>
<tr>
<td align="center"><sub>Digital image: <b>Inspired</b> (correct)</sub></td>
<td align="center"><sub>Upside down, tilted: <b>Connected</b> (wrong)</sub></td>
<td align="center"><sub>Upside down, bent: <b>Connected</b> (wrong)</sub></td>
<td align="center"><sub>Screen, frontal: <b>Inspired</b> (correct)</sub></td>
</tr>
</table>

<sub><i>What was the 4th most popular emotion?</i> Answers of Qwen2.5-VL-7B in our baseline. Images: WildDoc (ByteDance,
academic use), chart by Pew Research Center via ChartQA; downscaled.</sub>

</div>

Registering every photo to its digital original shows where the loss comes from: **55% of the photos are not
upright**. They are turned by 90, 180 or 270 degrees, and no EXIF tag records it. On the held-out subset the model
scores 83.7 on upright ChartQA photos and 57.8 on turned ones. The paper names preprocessing as a direction for
future work but does not measure it; this project does.

## Method

<p align="center">
<img src="docs/assets/pipeline.svg" width="900" alt="(a) Pipeline: photo, page detection, rectification, orientation, quarter turn, frozen Qwen2.5-VL-7B, answer. When no page is found, a fallback view is used for the orientation decision only. (b) Inside the orientation block: text evidence feeds text-line cues, layout cues and a character-shape vote; their features feed an axis classifier and a direction classifier; the decision turns the page only when the probability of the best quarter turn is at least tau.">
</p>

Every step is classical image processing. The two learned parts are small linear classifiers: one is trained on
synthetic text rendered in 17 fonts and degraded like a phone photo, the other has 18 parameters fitted on the
development photos.

| Step | Methods | Code |
|:---|:---|:---|
| Page detection | Gaussian smoothing, Canny edges at three thresholds, morphological closing, paper mask (Otsu threshold, low HSV saturation), contour polygon approximation (Douglas-Peucker), convexity and corner-angle checks, edge-based corner refinement, weighted ranking of candidate quadrilaterals, vetoes against borders that cut through text or follow the desk, inward refit of sides that spill onto the desk | [`geometry.py`](bbl/preprocess/geometry.py), [`page_candidates.py`](bbl/preprocess/page_candidates.py) |
| When no page is accepted | Screens: bright regions with a dark surround after a morphological closing. Paper on a light table: Laws texture energy, paper is smooth and the table is not. Pages cut by the frame: probabilistic Hough lines for the visible sides, the image border for the missing ones | [`screen.py`](bbl/preprocess/screen.py), [`geometry.py`](bbl/preprocess/geometry.py), [`page_candidates.py`](bbl/preprocess/page_candidates.py) |
| Rectification | Homography from the four page corners, bicubic perspective warp | [`geometry.py`](bbl/preprocess/geometry.py) |
| Fallback view, when no page is found | Otsu threshold on the morphologically closed background, minimum-area rectangle, projection-profile deskew, inversion of dark pages | [`fallback.py`](bbl/preprocess/fallback.py) |
| Text evidence | Sauvola adaptive binarisation, removal of ruling lines by morphological opening, connected components filtered by size and shape; on a paper page only marks on a bright background count (morphological closing), so wood grain and shadows do not vote | [`evidence.py`](bbl/preprocess/orientation/evidence.py) |
| Text-line cues | Glyph bottoms align on a baseline while tops do not; decimal points sit at the bottom of a line | [`cues.py`](bbl/preprocess/orientation/cues.py) |
| Layout cues | Bars of a chart share one baseline; nearest-neighbour alignment and projection energy of the characters give the text axis | [`cues.py`](bbl/preprocess/orientation/cues.py) |
| Character-shape vote | HOG descriptor and an 8x8 patch of every character, multinomial logistic regression over the four quarter turns, log-probabilities summed over the page; trained on synthetic text with perspective, curl, shading, blur, low resolution and JPEG compression | [`charshape.py`](bbl/preprocess/orientation/charshape.py) |
| Decision | Two-stage logistic regression: first the text axis, then its direction; when the result is unsure, the same evidence from a second view (another scale, turned by 90 degrees) is averaged in; the page is turned only when the best of the four turns reaches probability 0.5 | [`fusion.py`](bbl/preprocess/orientation/fusion.py) |

Three rules hold throughout. The model stays frozen, so every change in accuracy is caused by the image. When the
evidence is weak, the photo is left as it is. Every comparison is paired: all variants see the same photos.

**Optional AI backup.** Neural components can be switched on where the classical steps give up, and nowhere else:
when no page is found, a neural corner detector ([DocAligner](https://github.com/DocsaidLab/DocAligner), Apache-2.0)
proposes the four corners; when the orientation decision is not clear, a document-orientation classifier
([PP-LCNet](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx), Apache-2.0) votes on nine page tiles and
on the whole page, and only if it does not agree with itself does the reading direction of the Tesseract OCR engine
decide. The main result stays fully classical (`rectify+orient`); the backup is a separate setup
(`rectify_ai+orient_ensemble`) and is always reported next to it.

### Single-photo correction for folded pages

Use [`single_photo`](bbl/preprocess/single_photo.py) on one RGB photo when folds, shadows or curved
table rows make the standard crop unreliable. The default pipelines stay unchanged.

```python
from bbl.preprocess import apply_pipeline

corrected, report = apply_pipeline(rgb, "single_photo")
```

The method keeps the reading direction fixed while it checks the crop. If print continues beyond a
suspected fold, it can expand one edge or keep the full frame. For curved tables, it follows at least
four lines and samples the original photo once through the combined perspective and curvature map.
It keeps the result only if the same lines become straighter and OCR finds more high-confidence words
without losing character support.

For uncertain rotations, the method checks the common baseline of chart bars and can compare OCR
readability at four quarter turns. Install Tesseract with English language data and put `tesseract`
on your `PATH` to enable OCR. Without it, geometric checks still run and the table mesh is skipped.

| Before · `rectify+orient` | After · `single_photo` |
|:---:|:---:|
| ![Upside-down blue bars on a crumpled page in shadow](docs/assets/single-photo/chart-before.jpg) | ![Upright bars with the year labels below the chart](docs/assets/single-photo/chart-after.jpg) |
| **Inverted chart** · The year labels are above the bars. | The common baseline supports a 180° turn. |
| ![Crop ending at a fold just after the acquisition dates](docs/assets/single-photo/fold-before.jpg) | ![Full table with the consideration and segment columns visible](docs/assets/single-photo/fold-after.jpg) |
| **Missing columns** · A crease was mistaken for the right edge. | Keeping the full frame restores the *Consideration* and *Segment* columns. |
| ![Curved football statistics table with bowed rows](docs/assets/single-photo/table-before.jpg) | ![Same table after the mesh straightens the rows](docs/assets/single-photo/table-after.jpg) |
| **Curved table** · The rows dip near the center. | The mesh reduces the bend while retaining the original text. |

<sub>Downscaled development examples from WildDoc (academic use), in order: Statista via ChartQA
(augmented 1301, capture 1), a financial filing via FinTabNet / TableVQA (89, capture 2), and a
Wikipedia table via TabFact / TableVQA (314, capture 1). The two columns show actual pipeline outputs.</sub>

On 35 distinct development photos selected for difficult or changed cases, the number with correct
orientation rose from 20 to 35 with OpenCV 4.11 and Tesseract. These examples were used during
development. The comparison measures orientation only. The benchmark scores below remain unchanged.

In a separate 2,000-photo comparison using the same Qwen2.5-VL-7B settings and classical page
geometry for all variants, `single_photo` scored 70.15% per-photo accuracy, compared with 69.55%
for `rectify+orient` and 70.35% for `rectify+orient_ensemble`. Against the classical pipeline it fixed
14 answers and broke 2. Use `single_photo` as an optional correction for difficult inputs.

## Results

All numbers are Qwen2.5-VL-7B accuracy in %. Two scores are reported. The **official** score is the WildDoc metric,
unchanged. The **format-robust** score additionally accepts a ChartQA answer whose only error is a trailing `%` or a
thousands separator (`62%`, `18 762.59`, `18,762.59`), which the official metric reads as a different number.

The work proceeds in three phases, each on photos the previous phase never used:

| Phase | Photos | Role |
|:---|:---:|:---|
| 1 | 400 development photos | Every method, threshold and weight was developed here, together with synthetic text and page-corner labels outside WildDoc |
| 2 | 2,000 photos | Untouched until phase 1 was frozen; measured once, now the working set for the remaining problems |
| 3 | all 16,000 photos | The frozen system, run once. Reported on all 16,000 for the comparison with the paper, and separately on the 13,600 photos outside the development and phase 2 sets |
| 4 | 6,832 + 6,768 photos | After phase 3 the 13,600 photos were split by question group: the fixes for the remaining errors are developed on one half (together with phases 1 and 2), and measured once on the other half, which nobody looks at before |

### Accuracy

<div align="center">

| Development photos (400) | Raw photo | First version | End of phase 1 | **Ours** | Ours + AI backup | Digital image |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| ChartQA, official | 58.8 | 73.3 | 76.7 | **77.1** | 77.9 | 88.3 |
| TableVQA, official | 68.8 | 76.3 | 78.8 | **81.3** | 80.6 | 82.5 |
| Both, official | 62.8 | 74.5 | 77.5 | **78.8** | 79.0 | 86.0 |
| Both, format-robust | 68.3 | 81.0 | 83.5 | **84.3** | 84.5 | 87.0 |

| Phase 2 photos (2,000) | Raw photo | First version | End of phase 1 | **Ours** | Ours + AI backup | Digital image |
|:---|:---:|:---:|:---:|:---:|:---:|:---:|
| ChartQA, official | 56.1 | 67.3 | 70.2 | **73.1** | 74.1 | 88.3 |
| TableVQA, official | 55.5 | 59.4 | 61.6 | **63.9** | 64.8 | 77.5 |
| Both, official | 55.9 | 64.2 | 66.8 | **69.4** | 70.4 | 84.0 |
| Both, format-robust | 62.9 | 71.6 | 74.0 | **77.0** | 77.7 | 86.0 |

| Phase 3: full benchmark (16,000 photos) | Raw photo, ours | Raw photo, WildDoc paper | **Ours** | Ours + AI backup | Digital image |
|:---|:---:|:---:|:---:|:---:|:---:|
| ChartQA, official | 58.2 | 64.8 | **71.3** | 72.0 | 85.2 |
| TableVQA, official | 56.4 | 57.2 | **65.8** | 66.5 | 75.8 |
| Both, official | 55.8 | | **67.6** | 68.3 | 79.6 |
| Both, format-robust | 62.6 | | **73.7** | 74.3 | 81.0 |
| Both, official, the 13,600 photos outside phases 1 and 2 | 55.5 | | **67.0** | 67.7 | 78.8 |

</div>

*End of phase 1* is the frozen phase 1 system, measured once on the 2,000 photos before they were used for anything
else: it added +10.9 points (95% CI 8.6 to 13.3). Phase 2 then worked on these photos, first on page detection, then
on orientation and finally on the character-shape classifier, and the classical preprocessing now adds **+13.5
points** (95% CI 11.1 to 16.1, McNemar p < 0.001). Because the photos are now the working set, this number is
optimistic; the unbiased result comes from phase 3. On the development photos the phase 2 changes raise the official
score from 77.5 to 78.8 (page detection +0.8; the orientation changes fix two answers and break two; the retrained
character shapes fix two). The AI backup adds about one point on the 2,000 photos (21 answers fixed, 2 broken) and a
quarter point on the development photos (2 fixed, 1 broken). Consistency, the share of questions answered correctly
on all four photos, rises from 33.7 to 64.3 on ChartQA and from 31.0 to 46.5 on TableVQA. *First version* is the same
pipeline with the earlier rule-based orientation, three cues tried in a fixed order (commit `5ce22bb`). TableVQA is
the mean over its four subsets, as in the official metric.

**Phase 3.** The frozen system was then run once on all 16,000 photos. The classical preprocessing adds **+11.9
points** (95% CI 11.1 to 12.7, McNemar p < 0.001): +13.1 on ChartQA and +9.4 on TableVQA. On the 13,600 photos outside
the development and phase 2 sets it adds +11.5 (95% CI 10.6 to 12.3), a little below the +13.5 measured on the phase 2
working set. Every subset gains, from +4.5 on TableVQA vtabfact to +16.5 on ChartQA augmented. Half of the gap to
the digital image is closed: 49% on ChartQA (58.2 to 71.3, digital 85.2) and 48% on TableVQA (56.4 to 65.8, digital
75.8). On the digital images our scores are close to the paper's (85.2 and 75.8 against 87.6 and 75.9). The corrected
photos also score above the paper's raw results, which are higher than ours: by 6.5 points on ChartQA and 8.6 on
TableVQA.
The AI backup adds 0.7 points (151 answers fixed, 39 broken). Consistency rises from 40.6 to 61.4 on ChartQA and from
34.4 to 49.2 on TableVQA.

Our raw ChartQA score is 6.6 points below the paper's although the prompts are identical and our scorer reproduces the
paper's released 72B results (66.29 / 64.87 against 66.5 / 64.8); the cause is not known. One known difference: we cap
the model input at 3.2 megapixels instead of 12.8. This does not change the picture: on the 1,815 of the 2,000 photos
that are not reduced at all, the setting is identical to the paper's and the format-robust score goes from 63.1 to
74.3, the same gain as on all photos.

[DocIntent (Huang et al., 2026)](https://arxiv.org/abs/2608.29037) also evaluates document image restoration on WildDoc.
It selects restoration tools based on the question and evaluates different base models. Its scores provide context
for restoration approaches. The raw and corrected runs above isolate preprocessing with the same model and settings.

### How much of the loss is recovered

<p align="center">
<img src="docs/assets/progress.svg" width="860" alt="Development photos: raw 69.8, orientation 74.8, page and perspective 79.1, decimal points 80.9, bar cue 82.6, new orientation 85.1, phase 2 85.4, character shapes 85.9, AI backup 86.1, goal 85.9 for the digital original.">
</p>

<p align="center">
<img src="docs/assets/progress_heldout.svg" width="860" alt="Phase 2, 2,000 photos: raw 64.6, first version 73.8, new orientation 76.2, page detection 78.0, orientation fixes 79.1, character shapes 79.3, AI backup 80.0, goal 86.8 for the digital original.">
</p>

<p align="center">
<img src="docs/assets/progress_full.svg" width="860" alt="Full benchmark, 15,964 photos: raw 62.8, frozen classical system 74.0, AI backup 74.6, goal 81.1 for the digital original.">
</p>

Each checkpoint adds one step to the previous ones. The goal is the model's accuracy on the digital original of the
same questions: what is left above it are the model's own errors, which no preprocessing can remove. The charts use
the format-robust score with the [benchmark issues](#benchmark-issues) corrected, identically for every bar and for
the goal. On the full-benchmark chart the corrections cover only the development and phase 2 photos, the only ones
audited. The development photos are where the system was built, so their chart is optimistic; on it, *phase 2*
combines page detection (85.9) and the orientation changes (85.4). On the phase 2 chart, *new orientation* is the first
measurement on photos the system had never seen; the three later steps were developed on these photos.

### Orientation

The largest single cause of wrong answers is a page that is not upright, so the orientation step was measured on
its own, without the model, on every photo that could be registered to its digital original:

<div align="center">

| Photos as captured, share upright after correction | Photos | First version | **Ours** | Ours + AI backup |
|:---|:---:|:---:|:---:|:---:|
| Development, phase 1 system (5-fold cross-validation by question) | 296 | 84.8 | **95.3** | |
| Phase 2 | 1,496 | 78.2 | **97.1** | 98.8 |
| Full benchmark, phase 1 system | 12,381 | 79.0 | 94.0 | |
| Full benchmark, frozen phase 3 system | 12,381 | 79.0 | **96.9** | 98.7 |

</div>

On the 1,496 phase 2 photos the share rose from 93.6 with the phase 1 system to 95.0 with the new page detection,
96.9 with the paper filter and the second view, the same as asking Tesseract for the orientation (96.9), and 97.1 with
the character-shape classifier retrained on degraded text. The retraining helps most on photos that cannot be
registered, such as crumpled sheets: counting also the 363 unregistered photos whose turn is known from keypoint angle
votes, 96.1% of 1,859 phase 2 photos end up upright, against 95.3% before (98.2% with the AI backup); 11 of the 14
additional upright photos are unregistered ones. On the full benchmark the frozen system turns 96.9% of the registered
photos upright, against 94.0% with the phase 1 system; on the 10,589 registered photos outside the development and
phase 2 sets the share is the same, 96.9% (98.6% with the AI backup).

<p align="center">
<img src="docs/assets/orientation_example.jpg" width="900" alt="Three photos: a ChartQA chart captured upside down, a TableVQA table captured sideways and a ChartQA chart captured sideways. For each, the page is found, the perspective removed, and the first version either leaves the page as it is or turns it the wrong way, while the new method turns it upright. The digital original is shown for reference.">
</p>

### Where the remaining loss comes from

On the 2,000 photos, the photos answered correctly on the digital image but wrongly after correction (with the AI
backup) account for 9.6 points (11.2 at the end of phase 1); on all 16,000 photos they account for 9.2 points. Every
one is listed with its cause in [`results/main/errors.csv`](results/main/errors.csv) and
[`results/full/errors.csv`](results/full/errors.csv):

| Cause | Points, 2,000 photos | Points, 16,000 photos |
|:---|:---:|:---:|
| Photo could not be registered to its digital image (crumpled sheets, screens, tables that differ from the release) | 2.8 | 3.2 |
| Page and orientation right, the model still answers wrongly | 4.6 | 4.9 |
| Photo still not upright | 0.4 | 0.5 |
| Upright, but no page found | 0.2 | 0.4 |
| Benchmark error (on 16,000 photos only the audited ones) | 1.6 | 0.2 |

Geometry and orientation are now a small part of the loss. The failing photos are no blurrier and show no more glare
than the correct ones. The released photos are about 1.5 megapixels, so detail lost in capture cannot be recovered by
any preprocessing. Part of the first row is orientation after all: keypoint angle votes give the quarter turn of 2,843
of the 3,619 photos that cannot be registered, and 7.2% of them stay sideways or upside down (3.0% with the AI backup),
against 3.1% of the registered photos; this costs 0.3 of the 3.2 points.

### How far can fixing the photo go

After phase 3, two upper bounds were measured on the 12,381 registered photos, using the registration to the digital
image that no real system has:

<div align="center">

| Input to the model, 12,381 registered photos | Official | Format-robust |
|:---|:---:|:---:|
| Raw photo | 57.0 | 63.9 |
| **Ours** | **69.1** | **75.3** |
| Ours + AI backup | 69.5 | 75.7 |
| Our page, perfect quarter turn | 69.7 | 75.9 |
| Photo warped onto the digital image with the homography of the registration | 68.1 | 74.2 |
| Digital image | 79.2 | 80.6 |

</div>

A perfect quarter turn adds 0.6 points, of which the AI backup already gets 0.4. Warping the photo onto the digital
image does not beat our page detection. The remaining 10 points between the best corrected photo and the digital image
are not geometry: they come from the capture itself (resolution, blur, lighting, crumpled paper) and from the model.
These runs are analyses after the freeze and not part of the evaluated system.

## Benchmark issues

While analysing the remaining errors we found problems in the released benchmark. The official scores above are
computed on the data exactly as released; the corrections are applied only where stated, and every one is listed with
its evidence in [`data/benchmark_corrections.csv`](data/benchmark_corrections.csv).

| Issue | Where | Effect |
|:---|:---|:---|
| The third ChartQA capture is a byte-identical copy of the first | all 2,500 ChartQA questions | ChartQA has three distinct photos per question, not four; we report results with and without the duplicate |
| Wrong gold label | 8 questions so far (for example TableVQA vtabfact 464, ChartQA augmented 1390, TableVQA vwtq 1299) | The image clearly shows another answer |
| Photo of a different document | 36 photos so far (for example ChartQA augmented 1666 captures 1-3; ChartQA human 55, all four captures, which show the chart of question 48; TableVQA fintabnetqa 203, all four captures, which show the table of question 110) | The question cannot be answered from these photos |
| Thousands separators in TableVQA | for example vwtq 1136 | The scorer reads `18,690` as text, so the correct `18690` counts as wrong |

The audit looked at the questions the model gets wrong even on the digital image, at photos answered differently
from the other photos of the same question, and at the photos that could not be registered to their digital image,
in the 400 development and the 2,000 phase 2 photos. Every photo of a different document was checked by eye next to
its digital image. The rest
of the benchmark has not been checked.

## What did not help

| Idea | Outcome |
|:---|:---|
| Photometric cleanup (denoising, illumination correction, sharpening, background whitening) | Lowered development accuracy from 78.5 to 76.8; not part of the system |
| Curved-page flattening with a thin-plate spline | Same accuracy as the plain homography (87.5 with perfect registration) |
| Upscaling photos with small text before the model | No gain on the development photos (official score unchanged, format-robust +0.25) |
| A majority vote over the answers for the raw, corrected and AI-corrected photo | Lower than the best single input (2,000 photos, official: 67.3 against 68.8) |
| A lower turning threshold when no page is found | No net change on the 2,000 photos |
| The largest quadrilateral inside the convex hull as an extra page candidate | No gain |
| Straightening bent table rows | Introduced artifacts |
| A gate that skips the geometry step when it may hurt | Did not generalise from the development photos |
| Chart-title position as an orientation cue | Correct direction in only 36-47% of the cases |
| Orientation votes in nine overlapping page tiles, majority over the tiles | No gain on the development photos; more photos turned wrongly on the 2,000 |
| A turning threshold of 0.55 instead of 0.6 on top of the phase 2 orientation | No gain on the development photos |
| Refitting the 18-parameter decision on more labelled photos, without changing the character shapes | No change on the 2,000 photos (1,771 against 1,772 of 1,859 upright); the character vote itself was wrong on most failures |

After phase 3, four more ideas were tried on the development and phase 2 photos, and the one that looked promising
there also on the 13,600 photos outside phases 1 and 2:

| Idea | Outcome |
|:---|:---|
| Sharpening (unsharp mask) the blurriest fifth of the pages | Lower on both sets (2,000 photos: 69.40 to 69.20; development: 78.75 to 78.25) |
| Choosing between the raw and the corrected photo by the model's own token probabilities | More answers broken than fixed at every margin tried; at best unchanged (69.40) |
| Upscaling small table pages to 2.4 megapixels (Lanczos) | TableVQA +1.6 on the 2,000 photos (19 answers fixed, 6 broken), but not on the 13,600 photos: +0.16 overall (p = 0.21) and TableVQA lower |
| Widening the page quadrilateral by 4% so that a tight crop keeps the page border | Lower on both sets (2,000 photos: 69.40 to 69.05); the harmful crops are large ones along a fold |

## Future work

- Orientation of crumpled sheets and of photos that cannot be registered, which stay sideways or upside down more
  than twice as often as the registered ones.
- Page detection: a side that runs along a fold or crease cuts off columns or axis labels.
- A learned dewarping model for crumpled and bent sheets, inside the AI backup.
- An audit of the 13,600 photos outside phases 1 and 2 for benchmark errors.
- Other vision-language models, in particular models that cope poorly with rotated input, to see how the gain
  depends on the model.

## Repository

```
bbl/
  data.py, prompts.py, vlm.py         WildDoc data, official prompts, frozen Qwen2.5-VL-7B
  scoring.py, wilddoc_utils.py        official WildDoc metric (vendored) and the format-robust score
  runs.py                             run folders, configuration and scores
  preprocess/
    __init__.py, pipelines.py         registry of corrections, chained with "+"
    imaging.py                        shared image helpers
    geometry.py                       page detection, rectification, skew
    screen.py, page_candidates.py     screens, pages cut by the frame, the surface veto
    fallback.py                       analysis view when no page is found
    photometric.py, scan.py           photometric stages and the full scan pipeline (evaluated, not used)
    orientation/
      evidence.py, cues.py            text evidence and the classical cues
      charshape.py, fusion.py         character-shape vote and the decision
      ocr.py                          rule-based cascade and the Tesseract reading used by the AI backup
      document.py                     optional document-orientation classifier (AI backup)
      models/                         the two classifiers as plain NumPy arrays
    page_ai.py                        optional neural corner detector (AI backup)
  corrections.py                      benchmark corrections, applied only where stated
scripts/                              evaluation, training, analysis and figures
tests/                                unit and regression tests
configs/, data/subsets/               subset definitions
data/benchmark_corrections.csv        benchmark errors found, with evidence
results/                              configuration, predictions and scores of every reported run
docs/                                 figures, their sources and the method details
```

Available corrections, chained with `+` on the command line:

| Name | What it does |
|:---|:---|
| `rectify` | Finds the page and warps it to a rectangle |
| `orient` | Turns the image by a quarter turn when the orientation evidence is strong (the method above) |
| `crop` | Cuts the box around the detected page without warping; a control for the zoom effect of `rectify` |
| `rectify_a4` | As `rectify`, snapped to the A4 aspect ratio when the page looks like a full sheet |
| `rectify_ai` | As `rectify`; when no page is found, a neural corner detector proposes the corners (AI backup) |
| `orient_ai` | As `orient`; when the decision is not confident, Tesseract's reading direction decides (AI backup) |
| `orient_ensemble` | As `orient`; below probability 0.9 (0.95 without a page) the PP-LCNet classifier decides, then Tesseract (AI backup) |
| `orient_rules` | The rule-based cascade of three cues, revised with an axis gate |
| `orient_auto` | Asks a locally installed Tesseract for the orientation, with the rules as fallback (not classical) |
| `single_photo` | Optional correction with extra direction, crop and curved-table checks |
| `scan`, `scan_ocr` | The full scan pipeline with photometric stages |

The evaluated system is `rectify+orient`; with the AI backup it is `rectify_ai+orient_ensemble`.

## Reproducing the results

```bash
git clone --recurse-submodules https://github.com/javadibrahimli/fix-the-photo.git
cd fix-the-photo
pip install -r requirements-dev.txt
python -m pytest -q
```

Data and subsets (see [CONTRIBUTING.md](CONTRIBUTING.md) for the clean-image download):

```bash
python -c "from huggingface_hub import snapshot_download as d; d('ByteDance/WildDoc', repo_type='dataset', local_dir='data/wilddoc')"
python scripts/make_subset.py configs/subset_dev.json
python scripts/make_subset.py configs/subset_main.json
python scripts/match_clean.py --subset dev          # registration to the digital originals
```

Model runs (GPU) and orientation without the model (CPU):

```bash
python scripts/run_eval.py --subset dev --pipeline raw
python scripts/run_eval.py --subset dev --pipeline rectify+orient
python scripts/run_eval.py --subset dev --pipeline raw --source clean
python scripts/compare.py --subset dev --runs rectify+orient
python scripts/eval_orientation_photos.py --subset main
python scripts/error_table.py --subset main          # every wrongly answered photo with its cause
python scripts/plot_progress.py --subset main
```

The AI backup needs the corner model and the orientation model (downloaded once, not part of the repository), ONNX
Runtime, and a local Tesseract installation for the reading direction:

```bash
pip install onnxruntime
python scripts/get_docaligner.py
python scripts/get_orientation_model.py
python scripts/run_eval.py --subset main --pipeline rectify_ai+orient_ensemble
```

Phase 3, the frozen system on all 16,000 photos:

```bash
python scripts/make_subset.py configs/subset_full.json
python scripts/run_eval.py --subset full --pipeline raw
python scripts/run_eval.py --subset full --pipeline rectify+orient
python scripts/run_eval.py --subset full --pipeline rectify_ai+orient_ensemble
python scripts/run_eval.py --subset full --pipeline raw --source clean
python scripts/compare.py --subset full --runs rectify+orient rectify_ai+orient_ensemble
python scripts/error_table.py --subset full
python scripts/plot_progress.py --subset full
```

The two classifiers are stored in `bbl/preprocess/orientation/models/` and can be retrained (needs scikit-learn):

```bash
python scripts/train_charshape.py              # character shapes, degraded synthetic text
python scripts/angle_labels.py --subset dev    # turn of the unregistered development photos (keypoint angles)
python scripts/train_fusion.py                 # decision, development photos only
```

Method details and all measurements: [docs/preprocessing.md](docs/preprocessing.md).

## References

The methods build on the following work.

| Topic | Reference |
|:---|:---|
| Benchmark | Wang et al., *WildDoc: How Far Are We from Achieving Comprehensive and Robust Document Understanding in the Wild?*, EMNLP 2025 |
| Model | Qwen Team, *Qwen2.5-VL Technical Report*, arXiv:2502.13923, 2025 |
| Datasets | Masry et al., *ChartQA*, Findings of ACL 2022; Kim et al., *TableVQA-Bench*, arXiv:2404.19205, 2024 |
| Binarisation | Sauvola and Pietikäinen, *Adaptive document image binarization*, Pattern Recognition, 2000 |
| Character features | Dalal and Triggs, *Histograms of oriented gradients for human detection*, CVPR 2005 |
| Degraded training text | Baird, *Document image defect models*, in Structured Document Image Analysis, Springer, 1992 |
| Layout and text axis | O'Gorman, *The document spectrum for page layout analysis*, IEEE TPAMI, 1993 |
| Up/down orientation | Caprari, *Algorithm for text page up/down orientation determination*, Pattern Recognition Letters, 2000; Aradhye, *A generic method for determining up/down orientation of text in roman and non-roman scripts*, Pattern Recognition, 2005 |
| OCR-based orientation | Unnikrishnan and Smith, *Combined script and page orientation estimation using the Tesseract OCR engine*, MOCR 2009 |
| AI backup: page corners | DocsaidLab, [DocAligner](https://github.com/DocsaidLab/DocAligner), heatmap-based document corner detection, Apache-2.0 |
| AI backup: document orientation | PaddlePaddle, [PP-LCNet_x1_0_doc_ori](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx), lightweight CPU classifier of PaddleOCR, Apache-2.0; Cui et al., *PP-LCNet: A Lightweight CPU Convolutional Neural Network*, arXiv:2109.15099, 2021 |
| AI backup: reading direction | Smith, *An overview of the Tesseract OCR engine*, ICDAR 2007 |

<details>
<summary><b>BibTeX</b></summary>
<br>

```bibtex
@inproceedings{wang2025wilddoc,
  title     = {WildDoc: How Far Are We from Achieving Comprehensive and Robust Document Understanding in the Wild?},
  author    = {Wang, An-Lan and Tang, Jingqun and Lei, Liao and Feng, Hao and Liu, Qi and Fei, Xiang and Lu, Jinghui and Wang, Han and Liu, Weiwei and Liu, Hao and Liu, Yuliang and Bai, Xiang and Huang, Can},
  booktitle = {Proceedings of EMNLP},
  year      = {2025}
}

@article{qwen2025qwen25vl,
  title   = {Qwen2.5-VL Technical Report},
  author  = {{Qwen Team}},
  journal = {arXiv preprint arXiv:2502.13923},
  year    = {2025}
}

@inproceedings{masry2022chartqa,
  title     = {ChartQA: A Benchmark for Question Answering about Charts with Visual and Logical Reasoning},
  author    = {Masry, Ahmed and Long, Do Xuan and Tan, Jia Qing and Joty, Shafiq and Hoque, Enamul},
  booktitle = {Findings of ACL},
  year      = {2022}
}

@article{kim2024tablevqa,
  title   = {TableVQA-Bench: A Visual Question Answering Benchmark on Multiple Table Domains},
  author  = {Kim, Yoonsik and Yim, Moonbin and Song, Ka Yeon},
  journal = {arXiv preprint arXiv:2404.19205},
  year    = {2024}
}
```

</details>

## License

Released under the [GPL-3.0 license](LICENSE), since the scoring code is derived from the GPL-3.0 WildDoc repository.
The datasets keep their own licenses; the example images in `docs/assets` are downscaled WildDoc photos for
illustration only.
