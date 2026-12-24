<div align="center">

<picture>
<source media="(prefers-color-scheme: dark)" srcset="docs/assets/logo_dark.svg">
<img src="docs/assets/logo.svg" width="84" alt="Logo: a dashed, tilted frame (the phone photo) behind a straight frame (the corrected page)">
</picture>

# Fix the Photo, Not the Model

**Classical page rectification and orientation let a frozen vision-language model<br>read phone photos of documents, charts and tables**

Javad Ibrahimli<sup>*</sup> &nbsp;&middot;&nbsp; Deniz Karhan<sup>*</sup>

<a href="mailto:ibrahimli21@itu.edu.tr">ibrahimli21@itu.edu.tr</a> &nbsp;&middot;&nbsp; <a href="mailto:karhan26@itu.edu.tr">karhan26@itu.edu.tr</a>

*Advanced Topics in Image Analysis* (CRN 13500), Fall 2026-2027 &nbsp;&middot;&nbsp; Instructor: Assoc. Prof. Dr. Volkan Müjdat Tiryaki

<sub><sup>*</sup> Authors contributed equally to this work</sub>

**[Project page](https://javadibrahimli.github.io/projects/fix-the-photo/)** &nbsp;&middot;&nbsp; **[Method](#method)** &nbsp;&middot;&nbsp; **[Results](#results)** &nbsp;&middot;&nbsp;
**[Reproduce](#reproducing-the-results)** &nbsp;&middot;&nbsp; **[Development log](docs/development.md)** &nbsp;&middot;&nbsp;
**[Citation](#citation)**

<a href="https://arxiv.org/abs/2505.11015"><img src="https://img.shields.io/badge/WildDoc-EMNLP%202025-B31B1B?style=flat&logo=arxiv&logoColor=white" alt="WildDoc paper, EMNLP 2025"></a>
<a href="https://huggingface.co/datasets/ByteDance/WildDoc"><img src="https://img.shields.io/badge/dataset-WildDoc-FFD21E?style=flat&logo=huggingface&logoColor=black" alt="WildDoc dataset on Hugging Face"></a>
<a href="https://huggingface.co/Qwen"><img src="https://img.shields.io/badge/models-Qwen2.5--VL--7B%20%C2%B7%20Qwen3.5--9B%20(frozen)-615CED?style=flat&logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAACcAAAAoCAYAAAB99ePgAAAHLElEQVR42q2Ya4yUVxnHf88578yyCwvsQpcCESwQy6UsS9mFli%2BjTWtIaiNq1hpNrDatSeMHjY2aNG1aEtNEqEabqNVoTPxidVSSxqRemtiNiUhk3AWkarlUgglQiLAXht2Z9z1%2FP8w7y95mZ6bsmZz5NOfMc%2Fv%2Fn%2F9zjKaXHEBHL2snyrwaAnsAB8iMce945caQPS3kwRJuY7mmT%2FRjYGG8xCvBsRcBYICTaE2Mr7T36NNgCf3yt2OcNWeYPHlLlu%2FUIxPiNcXEGNGUXwQMEBfbWtn6v1aKjGFsIMx7bx6BhdswTgbY1n6id%2F7NccHdCM2KvogtIvLGc2OD9o3mymW6gVHDZ3N4Biw%2B%2F7a%2BKMdmYhIMP0cunAKS8Vh7t45PxBiWJn8OiyIPmSxvDR%2BzczMNtGZAsOp%2BVo7c4F%2BCZQire941XFdFbzw2NmS%2FqpZO44BIQTBW5IAcHQRCA46JpM4nkCghlmhLAj9c06cV5AnVYLhGQbCsTz1BPEFCmDOdcwXF8PNu8BgRgViOzpESz4GpEoxp3suRm2HsAIF%2BjLwlbd06HBz7mY3QhVgCMGOiPcu2d9P6i24h0QIDc0A%2BLydkbXAPAWHvgRsbibIIeBa5LJuBc%2FRjUWqYOnr1vgAPRsYiQLFRVsKbIwU7a8Bi05uJsSlFqVvwyDkMcS0kFFLuCwayzt1suTnBAI6V00AvRiLHvtFBO3Ln%2FVo%2FfIOTEq1prdoCRq1sERkTXyset0PVOneG6eY435WxUjETiokVEyuhJFgaB76Xyym6dMTOe89ByxAhTCzQFiIiQ%2BDMmtW8DHIVxIIt7dWnymV%2BrkACM1BYZXt4cmzIfrw%2Bp0VXrvNTwX5XIXC7jQgq%2FQoy3ok8nx0t2NGpRGxt3Tob4K4pDZwZvdKAS61dbLn2hg0DbHhQ65ZkWFR6LxYFLEmpKAuUYzR2jfMXC1as1v9kvlu3q6xKxKyGfzERkQ8cvHHCvs4uZShYeeEBO1tiWVu3Dgdjf8r6rkb4ZUYp49k%2BMshZcng%2BWEdpTF0H0i6Tt6TzPq1NAp8pjbMyiBBFKPIcGz5mv57VW%2B%2FYq42jYwwiFtesIZEQ4V3gcPGEfXxq%2F2tG0SzZRWcScxTHhmmsYODFC2NDdmBab73yFzvrjW%2Bbx6Ea0TA8MYmMjy3bpQ%2BRb1JI9uPAQkh4QY4NKk9hhZiyYuIk8OyKXt09o7fKtS3nJQX%2Bi8NBTQMRUCrxrf5%2BefKTEamvaPKEjl7do8AXUhLPYkTpziCQEd0sc2hqb3XkcFcGbCzjecYqLF1Le3kSEjw7Xz%2FN58EScg0IgH7MMJXKvKTUkFmlU2n%2BieCRpT16qJoZS713EmFxD0cC7CGpISRTajG4tLqLLefeYLQCGNN8iqZ9hx6Ojd8qrnkvQILDmzi5u4N7B7oq6BD9YGZqiXjaqmKnlnwMJHKsvnyVZ8BCpZ5qgCCPtm5VNhaHVBEN85VBJTOO7YXrPE7eEpvpZVu3fhEcn6S2lwKEUco4ukeHOFNJ04wBJaeIAYvbe%2FSlMnyH%2BaM2i%2FQ7W9huM6V41x7uGC2mUryWlK9LLZW77uxhxXDgn4KOhmR95e6Axzn4gZspxYtl9sqRqfa%2ButRyrx6YRS3pXSOB5%2BVYQUAN92DDEZACn7MpnmpNH53XJjidehrqyPhKAcPgRz5AX746e1ZoJnT0sm28xN%2BlydZozQgC4Kqb4qlGyjybDjBxA%2FOFT1G98%2FW3eRwskFOU4qlCHY5MSk3NKJeAwzKeb1q1n3X1asNoiVMSLU2MjQHDHFx4fwfb3hqgCBbad%2BnhOKlLHZXanVo%2BRoKjxcTxrffR5ybZOMtmHIua9NQQFsS6C8OsBrRpn1rickPUITzeIqLJ7Wkxg2yGLxd%2BZOWoqjpDQoHANRzLmzAwYDiDk53LuDCK6eJFPYVjSx3qEIZ5eDEkZAXtiOAixrOOw9cL9meQs2kct0NflXFQMWWsDmJvKeVMZHx0dNBe69qjVSM3OcV81CESPN6JPxVP2AO1VYxVG3dF0qzPkX33Gv%2BQY6Pi%2BdNiIpDB%2BcDvi8dtn4C2Hfq%2BjKdUe7YVENLU7R4uMMQmMqzlFkd2oSpn2sxXnvZd2hMn%2FMzEXVZ7ypIqKR1sb%2BHRy0ftP8v61FOa4G%2FS5Jma5G0JP7l50p6opwttrnBu2qeWjGdd5OegkwmgBYrjJGf%2BwFlLw7%2B4R6%2FG8CjzR00Go4uzbLla4NKcba%2F2E5gJ5M78ziaA0429EMmbWWKwUYFgVnMWCRbhvXjxasEuVnvvfPfP4aEFkPF8HbQeSP8yh4UBSOCwc%2FSm9TYXsToCZ1Z08PIYcgyQLOyza%2B35gFUP0TZymVOCdbNePNOJ3hufGBu03zQ6gyzMk0L6Z0t61J8Yv1Q8hSerIAj8cfyEfbiZV%2FaFeZDJWwLyN4Ys78UhcxTTWURUIP%2FXFs%2BTqkRZjd77fxh5rMSqC2AhAAAAAElFTkSuQmCC" alt="Qwen2.5-VL-7B and Qwen3.5-9B, frozen"></a>
<a href="https://huggingface.co/OpenGVLab/InternVL3_5-8B-HF"><img src="https://img.shields.io/badge/model-InternVL3.5--8B%20(frozen)-2E6BE6?style=flat&logo=data%3Aimage%2Fpng%3Bbase64%2CiVBORw0KGgoAAAANSUhEUgAAABwAAAAcCAMAAABF0y%2BmAAAAflBMVEVjmP9gnv8Ua%2FFglv9Jiv8ABPt1e%2F8MVOCLrv%2BEq%2F8NWOwMVOOCrf%2BBq%2F%2F6%2Bv8A%2F%2F86h%2F8AP789gv9%2F%2F%2F8ASLYAf38AAABIi%2F5Nk%2F%2BKt%2F9%2BqP9%2Bp%2F8NV%2BmSwv9Gh%2F59p%2F8AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA9ZHOzAAAAIHRSTlOfFA7PWQICWR9Z4Zz2oAEBFwRsAgcCAPn%2B%2FlBu%2Bv4r7N9m0JsAAAFoSURBVHjadZJbdoMwDEQl2caYV5KmtQ0hZP%2B77MhACj0th59kNLqSGIr74%2BQSfz10%2FOH%2BEcUtxFHkLFabGCkbjrE6O1mbOXdNKbFdYnWQ0SsOarQpE%2Bdkj2YyPaP6wgZG0oKDTI%2FnA2ZXjNqZMsbYtqJ6pAAz5bTYnKiglzfz9ZpGw4sxEZ1LAeO9XMq0NE5mnHp7xf%2FmnkpBtlGKCCjhHcNC2WqBaMEmAjqNmItCsJi5FGD79Qg1oJ1ypzHAtKLXO%2BIIK9R00%2BvFMC5a8L4QOtLGrSlVlJL1jRe5OYi8Qx%2FP8KGXMDLPjS%2FMgU0XAO0A7a8YOcMIZ%2BsFouP%2BsUMH3UOaVnwDN5XvX4PYF6ju4UTaeZ5br0kYqlj3OzQnLpJC15jgkDXrpr1kwjjz7D%2Fjl%2BwZqmOcuqCbctvMrej3%2F0mf9mYa2foi3dw5mjhn3VH0fpPOuR3ukQNK3gE9hXoNj%2FydeJj5mNtvnHA0D5S3voEAAAAASUVORK5CYII%3D" alt="InternVL3.5-8B, frozen"></a>
<a href="https://opencv.org/"><img src="https://img.shields.io/badge/preprocessing-OpenCV-5C3EE8?style=flat&logo=opencv&logoColor=white" alt="Preprocessing with OpenCV"></a>
<a href="pyproject.toml"><img src="https://img.shields.io/badge/python-3.10%2B-3776AB?style=flat&logo=python&logoColor=white" alt="Python 3.10+"></a>
<a href="LICENSE"><img src="https://img.shields.io/badge/license-GPL--3.0-555555?style=flat&logo=gnu&logoColor=white" alt="GPL-3.0 license"></a>

</div>

<br>

<p align="center">
<img src="docs/assets/answer_example.svg" width="860" alt="The same frozen Qwen2.5-VL-7B model answers a question about a bar chart. Given the raw, upside-down phone photo it answers 108.1, the value of another bar. Given the same photo after classical preprocessing (page detection, rectification, a 180 degree turn) it answers 197.1, the correct value.">
</p>

<p align="center"><sub><b>Figure 1.</b> The same frozen model, the same question, the same photo: wrong on the raw
photo, right after the classical preprocessing.</sub></p>

## Overview

Small vision-language models are often called too weak for document tasks, when much of the problem is the input: a
model that answers almost every question about a digital chart fails on a phone photo of the same printout, and more
than half of these photos are sideways or upside down. Fine-tuning is costly and must be repeated for every new model.
This project keeps the model frozen and fixes the photo instead: classical image processing finds the page, removes the
perspective and turns the page upright before the model sees it. The preprocessing runs on an ordinary CPU and contains
no neural network, so any model, small or large, gets the most out of what it already knows.

<div align="center">

| **+11.9** | **+6.3** | **+7.0** | **+18.0** | **0** |
|:---:|:---:|:---:|:---:|:---:|
| points on all 16,000 ChartQA and TableVQA photos | points on 4,000 DocVQA photos never used in development | points on a newer model, Qwen3.5-9B, nothing retuned | points on another model family, InternVL3.5-8B, nothing retuned | changes to the model; no GPU for the preprocessing |

</div>

**With the preprocessing, Qwen2.5-VL-7B scores above the ten times larger Qwen2.5-VL-72B on all three tasks of WildDoc.**
Its gain on Qwen3.5-9B is roughly two to three times that of DocIntent, the only other method that reports a same-model
gain on this benchmark, and the more a model suffers from rotated photos, the more it gains: InternVL3.5-8B answers 13%
of the questions on upside-down photos, and 72% after the preprocessing.

## The problem

[WildDoc](https://arxiv.org/abs/2505.11015) (EMNLP 2025) printed the test documents of DocVQA, ChartQA and TableVQA
and photographed each one four times under real conditions: tilted, upside down, bent, on a screen, in shadow. Humans
still answer 97.2% of the questions on these photos, so the information is visible. The models do not:

<div align="center">

<sub><b>Table 1.</b> Qwen2.5-VL-7B in the WildDoc paper.</sub>

| Task | Digital image | Phone photo | Loss |
|:---|:---:|:---:|:---:|
| DocVQA | 93.9 | 79.8 | -14.1 |
| ChartQA | 87.6 | 64.8 | -22.8 |
| TableVQA | 75.9 | 57.2 | -18.7 |

<table>
<tr>
<td align="center"><img src="docs/assets/example_clean.jpg" height="180" alt="Digital chart"></td>
<td align="center"><img src="docs/assets/example_photo_a.jpg" height="180" alt="Photo of the printed chart, upside down and tilted"></td>
<td align="center"><img src="docs/assets/example_photo_b.jpg" height="180" alt="Photo of the printed chart, upside down and bent"></td>
<td align="center"><img src="docs/assets/example_photo_c.jpg" height="180" alt="Photo of the chart on a screen"></td>
</tr>
<tr>
<td align="center"><sub>Digital image: <b>Inspired</b> (correct)</sub></td>
<td align="center"><sub>Upside down, tilted: <b>Connected</b> (wrong)</sub></td>
<td align="center"><sub>Upside down, bent: <b>Connected</b> (wrong)</sub></td>
<td align="center"><sub>Screen, frontal: <b>Inspired</b> (correct)</sub></td>
</tr>
</table>

<sub><i>What was the 4th most popular emotion?</i> Answers of Qwen2.5-VL-7B. Images: WildDoc (ByteDance, academic
use), chart by Pew Research Center via ChartQA; downscaled.</sub>

</div>

Registering every chart and table photo to its digital original shows where the loss comes from: **more than half of
the photos (54% of the 12,381 that can be registered) are not upright**. They are turned by 90, 180 or 270 degrees,
and no EXIF tag records it. On 2,000 held-out photos the model scores 83.7 on upright ChartQA photos and 57.8 on
turned ones. The paper names preprocessing as future work but does not measure it;
this project does.

## Method

<p align="center">
<img src="docs/assets/pipeline.svg" width="900" alt="(a) Pipeline: photo, page detection, rectification, orientation, quarter turn, frozen Qwen2.5-VL-7B, answer. When no page is found, a fallback view is used for the orientation decision only. (b) Inside the orientation block: text evidence feeds text-line cues, layout cues and a character-shape vote; their features feed an axis classifier and a direction classifier; the decision turns the page only when the probability of the best quarter turn is at least tau.">
</p>

<p align="center"><sub><b>Figure 2.</b> (a) The pipeline in front of the frozen model. (b) The orientation
decision.</sub></p>

| Step | What it does |
|:---|:---|
| **Page detection** | Finds the page as a quadrilateral: Canny edges at three thresholds, a paper mask, polygon approximation, corner checks and a ranking of candidates; dedicated detectors for screens, pages on light tables and pages cut by the frame |
| **Rectification** | Warps the page to a rectangle with the homography of its four corners |
| **Orientation** | Decides between the four quarter turns from text-line and layout cues and a character-shape vote, and turns the page only when the evidence is strong |
| **AI backup** (optional) | A neural corner detector when no page is found, and a document-orientation classifier when the decision is unclear; always reported separately |

Every step is classical image processing. The two learned parts are small linear classifiers: one is trained on
synthetic text rendered in 17 fonts and degraded like a phone photo, the other has 18 parameters. When the evidence is
weak, the photo is left as it is.

<details>
<summary><b>All processing steps and their code</b></summary>
<br>

| Step | Methods | Code |
|:---|:---|:---|
| Page detection | Gaussian smoothing, Canny edges at three thresholds, morphological closing, paper mask (Otsu threshold, low HSV saturation), contour polygon approximation (Douglas-Peucker), convexity and corner-angle checks, edge-based corner refinement, weighted ranking of candidate quadrilaterals, vetoes against borders that cut through text or follow the desk, inward refit of sides that spill onto the desk | [`geometry.py`](bbl/preprocess/geometry.py), [`page_candidates.py`](bbl/preprocess/page_candidates.py) |
| When no page is accepted | Screens: bright regions with a dark surround after a morphological closing. Paper on a light table: Laws texture energy, paper is smooth and the table is not. Pages cut by the frame: probabilistic Hough lines for the visible sides, the image border for the missing ones | [`screen.py`](bbl/preprocess/screen.py), [`page_candidates.py`](bbl/preprocess/page_candidates.py) |
| Rectification | Homography from the four page corners, bicubic perspective warp | [`geometry.py`](bbl/preprocess/geometry.py) |
| Fallback view, when no page is found | Otsu threshold on the morphologically closed background, minimum-area rectangle, projection-profile deskew, inversion of dark pages | [`fallback.py`](bbl/preprocess/fallback.py) |
| Text evidence | Sauvola adaptive binarisation, removal of ruling lines by morphological opening, connected components filtered by size and shape; on a paper page only marks on a bright background count | [`evidence.py`](bbl/preprocess/orientation/evidence.py) |
| Text-line cues | Glyph bottoms align on a baseline while tops do not; decimal points sit at the bottom of a line | [`cues.py`](bbl/preprocess/orientation/cues.py) |
| Layout cues | Bars of a chart share one baseline; nearest-neighbour alignment and projection energy of the characters give the text axis | [`cues.py`](bbl/preprocess/orientation/cues.py) |
| Character-shape vote | HOG descriptor and an 8x8 patch of every character, multinomial logistic regression over the four quarter turns, log-probabilities summed over the page; trained on synthetic text with perspective, curl, shading, blur, low resolution and JPEG compression | [`charshape.py`](bbl/preprocess/orientation/charshape.py) |
| Decision | Two-stage logistic regression: first the text axis, then its direction; when unsure, the evidence from a second view is averaged in; the page is turned only when the best of the four turns reaches probability 0.5 | [`fusion.py`](bbl/preprocess/orientation/fusion.py) |
| AI backup | [DocAligner](https://github.com/DocsaidLab/DocAligner) corners when no page is found; [PP-LCNet](https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx) orientation votes on nine tiles and the whole page when the decision is unclear, then the reading direction of Tesseract | [`page_ai.py`](bbl/preprocess/page_ai.py), [`document.py`](bbl/preprocess/orientation/document.py) |

More detail and all intermediate measurements: [docs/preprocessing.md](docs/preprocessing.md).

</details>

## Results

All numbers are accuracy in % with the official WildDoc metric, unchanged (ANLS for DocVQA, relaxed accuracy for
ChartQA, the mean over the four subsets for TableVQA). Every gain is paired: the same photos and the same frozen
model, with and without the preprocessing. The system was developed on 2,400 photos and frozen before it was run on
the rest; the evaluation protocol is described in the [development log](docs/development.md#evaluation-protocol).

### Main result

<div align="center">

<sub><b>Table 2.</b> Qwen2.5-VL-7B on all 16,000 ChartQA and TableVQA photos of WildDoc.</sub>

| Input | ChartQA | TableVQA | Both |
|:---|:---:|:---:|:---:|
| Raw photo (WildDoc paper) | 64.8 | 57.2 | |
| Raw photo (ours) | 58.2 | 56.4 | 55.8 |
| **Classical preprocessing** | **71.3** | **65.8** | **67.6** |
| Classical preprocessing + AI backup | 72.0 | 66.5 | 68.3 |
| Digital image | 85.2 | 75.8 | 79.6 |

</div>

The classical preprocessing adds **+11.9 points** (95% CI 11.1 to 12.7, McNemar p < 0.001), +13.1 on ChartQA and +9.4
on TableVQA, and closes half of the gap to the digital image. On the 13,600 photos never used during development it
adds +11.5 (95% CI 10.6 to 12.3). Every subset gains, from +4.5 to +16.5. The share of questions answered correctly on
all photos of a document rises from 40.6 to 61.4 on ChartQA and from 34.4 to 49.2 on TableVQA.

### Comparison with published results

<p align="center">
<img src="docs/assets/results_wilddoc.svg" width="900" alt="Dot plot of accuracy on WildDoc photos in three panels. Qwen2.5-VL-7B with our preprocessing: DocVQA 86.0, ChartQA 71.3, TableVQA 65.8. The same model on the raw photo in our run: 79.6, 58.2, 56.4. Models reported in the WildDoc paper: Qwen2.5-VL-7B 79.8, 64.8, 57.2; Qwen2.5-VL-72B 80.3, 66.5, 64.8; InternVL2.5-78B-MPO 69.5, 43.8, 45.8; GPT-4o 63.2, 30.3, 54.4; Gemini-1.5-Pro 81.0, 30.6, 67.3; Doubao-1.5-Pro 77.3, 79.5, 64.6. Dashed lines: the 7B on the digital images, 93.9, 87.6, 75.9.">
</p>

<p align="center"><sub><b>Figure 3.</b> Accuracy on WildDoc photos. This work: ChartQA and TableVQA on all 16,000
photos, DocVQA on 4,000 photos (1,000 random questions of 5,349). Other rows: WildDoc paper, Table 2. Dashed line: the
7B on the digital images.</sub></p>

With the preprocessing, the 7B model scores above the paper's Qwen2.5-VL-72B on all three tasks (86.0, 71.3 and 65.8
against 80.3, 66.5 and 64.8) and above every model of the paper on DocVQA; only Doubao-1.5-Pro on ChartQA and
Gemini-1.5-Pro on TableVQA remain higher.

Our setup matches the paper's: the prompts are identical, our scorer reproduces the paper's released 72B results
(66.29 and 64.87 against 66.5 and 64.8), our scores on the digital images are close to the paper's (85.2 and 75.8
against 87.6 and 75.9), and our raw DocVQA and TableVQA scores match it. Only our raw ChartQA score is 6.6 points
below the paper's, for a reason we could not find. The conservative comparison is therefore against the paper's own
raw numbers: **+6.2 on DocVQA, +6.5 on ChartQA and +8.6 on TableVQA**.

### Generalisation to a new task and other models

<p align="center">
<img src="docs/assets/results_generalisation.svg" width="900" alt="(a) Raw and corrected accuracy on the same photos for three models. Qwen2.5-VL-7B: DocVQA 79.6 to 86.0, ChartQA 59.6 to 71.0, TableVQA 55.1 to 64.1. Qwen3.5-9B: DocVQA 80.6 to 86.2, ChartQA 69.2 to 74.7, TableVQA 61.6 to 69.9. InternVL3.5-8B: DocVQA 62.0 to 77.8, ChartQA 58.3 to 78.7, TableVQA 43.2 to 58.3. (b) Gain on Qwen3.5-9B: ours +5.6 DocVQA, +5.5 ChartQA, +8.2 TableVQA; DocIntent +2.9, +1.7, +4.6.">
</p>

<p align="center"><sub><b>Figure 4.</b> (a) The frozen system on DocVQA, a task never used in development, and on
Qwen3.5-9B and InternVL3.5-8B, two models never used in development; the same photos for all three models. (b) Gain
over the raw photo on Qwen3.5-9B, this work against DocIntent.</sub></p>

<div align="center">

<sub><b>Table 3.</b> Same photos, all three models. ChartQA and TableVQA: 6,832 photos not used in development.</sub>

| Task | Photos | Qwen2.5-VL-7B | Qwen3.5-9B | InternVL3.5-8B |
|:---|:---:|:---:|:---:|:---:|
| DocVQA | 4,000 | 79.6 → **86.0** (+6.3) | 80.6 → **86.2** (+5.6) | 62.0 → **77.8** (+15.7) |
| ChartQA | 4,300 | 59.6 → **71.0** (+11.4) | 69.2 → **74.7** (+5.5) | 58.3 → **78.7** (+20.4) |
| TableVQA | 2,532 | 55.1 → **64.1** (+9.0) | 61.6 → **69.9** (+8.2) | 43.2 → **58.3** (+15.1) |

</div>

All gains have McNemar p < 0.001; on DocVQA the 95% intervals are 5.3 to 7.4 (7B), 4.6 to 6.7 (9B) and 14.1 to 17.4
(InternVL). Qwen3.5-9B runs with thinking off, greedy decoding and the longest image edge capped at 2,048 pixels, as in
DocIntent. It starts higher on raw ChartQA photos, so less is left to recover there; on DocVQA and TableVQA the gains of
the two Qwen models are similar. With the preprocessing, the older 7B scores above Qwen3.5-9B on raw photos on all three tasks.

InternVL3.5-8B comes from another model family and gains the most: +15.7 on DocVQA, +20.4 on ChartQA and +15.1 on
TableVQA. It runs with its official tiling (up to 12 tiles of 448 pixels and a thumbnail), greedy decoding and the
longest image edge capped at 2,048 pixels. Our raw TableVQA score equals the one DocIntent reports for this model
(43.2); our raw DocVQA and ChartQA scores are higher (62.0 and 58.3 against 56.1 and 48.3), as they are for Qwen3.5-9B.
Figure 5 shows where the gains come from. On the raw photos, InternVL3.5-8B is the model most hurt by rotation: it
answers 13.1% of the questions on upside-down photos and 67.5% on upright ones. After the preprocessing, the accuracy of
each model varies by at most 5.3 points across the four rotations, against up to 54.4 points on the raw photos.

<p align="center">
<img src="docs/assets/results_rotation.svg" width="900" alt="Accuracy by capture rotation, raw photo against corrected photo, for three models. Upright, 90 degrees clockwise, 180 degrees, 270 degrees clockwise. Qwen2.5-VL-7B raw 65.0, 52.9, 41.3, 50.7; corrected 68.7, 67.3, 67.5, 66.8. Qwen3.5-9B raw 70.3, 62.6, 56.7, 58.8; corrected 71.7, 75.3, 70.0, 71.5. InternVL3.5-8B raw 67.5, 47.5, 13.1, 46.6; corrected 70.8, 69.5, 71.7, 69.1.">
</p>

<p align="center"><sub><b>Figure 5.</b> Accuracy by how the photo was captured, on the 5,313 of the 6,832 ChartQA and
TableVQA photos that can be registered to their digital image; the same photos for all three models.</sub></p>

[DocIntent](https://arxiv.org/abs/2608.29037) is a training-free agent that calls neural restoration tools and uses
2.6 to 3.6 times as many tokens per question. On the same base model it gains +2.9 on DocVQA, +1.7 on ChartQA and +4.6
on TableVQA, about half or less of the gains above. The comparison is indicative, not head-to-head: DocIntent uses
its own photo selection, and its raw Qwen3.5-9B scores (82.5, 51.9 and 71.1) differ from ours.

### Orientation

<div align="center">

<sub><b>Table 4.</b> Share of photos upright after correction, on the 12,381 photos that can be registered to their
digital image.</sub>

| Version | Upright |
|:---|:---:|
| Raw photo | 46.3 |
| First, rule-based version | 79.0 |
| **Final classical system** | **96.9** |
| Final + AI backup | 98.7 |

</div>

<p align="center">
<img src="docs/assets/orientation_example.jpg" width="900" alt="Three photos: a ChartQA chart captured upside down, a TableVQA table captured sideways and a ChartQA chart captured sideways. For each, the page is found, the perspective removed, and the first version either leaves the page as it is or turns it the wrong way, while the new method turns it upright. The digital original is shown for reference.">
</p>

<p align="center"><sub><b>Figure 6.</b> Photos captured upside down or sideways: the first version leaves them or
turns them the wrong way, the final system turns them upright.</sub></p>

### What is left

<div align="center">

<sub><b>Table 5.</b> Upper bounds on the 12,381 registered photos, using the registration to the digital image that no
real system has.</sub>

| Input to the model | Accuracy |
|:---|:---:|
| Raw photo | 57.0 |
| **Classical preprocessing** | **69.1** |
| Classical preprocessing + AI backup | 69.5 |
| Our page with a perfect quarter turn | 69.7 |
| Photo warped onto the digital image | 68.1 |
| Digital image | 79.2 |

</div>

A perfect quarter turn adds only 0.6 points, and warping the photo onto the digital image does not beat our page
detection: geometry and orientation are close to their ceiling. The remaining 10 points come from the capture itself
(resolution, blur, lighting, crumpled paper) and from the model. A breakdown of every remaining error, the ideas that
did not help, and the errors we found in the benchmark itself are in the [development log](docs/development.md).

## Limitations

- Three open models from two families were tested. Closed models such as GPT-4o lose far more on WildDoc photos and
  remain untested.
- Our raw ChartQA score is 6.6 points below the paper's; the 3.2-megapixel input cap does not explain it.
- DocVQA was measured on 1,000 of its 5,349 questions.
- DocIntent is compared on the same base model, but not on the same photos and settings.

## Reproducing the results

```bash
git clone --recurse-submodules https://github.com/javadibrahimli/fix-the-photo.git
cd fix-the-photo
pip install -r requirements-dev.txt
python -m pytest -q
python -c "from huggingface_hub import snapshot_download as d; d('ByteDance/WildDoc', repo_type='dataset', local_dir='data/wilddoc')"
```

Table 2 (GPU), with the digital originals described in [CONTRIBUTING.md](CONTRIBUTING.md):

```bash
python scripts/make_subset.py configs/subset_full.json
python scripts/run_eval.py --subset full --pipeline raw
python scripts/run_eval.py --subset full --pipeline rectify+orient
python scripts/run_eval.py --subset full --pipeline raw --source clean
python scripts/compare.py --subset full --runs rectify+orient
python scripts/error_table.py --subset full          # every remaining error with its cause
```

Table 4, the orientation step without the model, and the registration it is measured against:

```bash
python scripts/match_clean.py --subset full          # registration of every photo to its digital image
python scripts/eval_orientation_photos.py --subset full
```

Table 3 and Figures 3 to 5. Qwen3.5-9B and InternVL3.5-8B need `transformers` 5 and write to `<pipeline>_<model>`:

```bash
python scripts/make_subset.py configs/subset_docvqa.json
python scripts/make_subset.py configs/subset_phase4_dev.json
python scripts/run_eval.py --subset docvqa --pipeline raw
python scripts/run_eval.py --subset docvqa --pipeline rectify+orient
python scripts/run_eval.py --subset docvqa --pipeline raw --model qwen3.5-9b
python scripts/run_eval.py --subset docvqa --pipeline rectify+orient --model qwen3.5-9b
python scripts/run_eval.py --subset phase4_dev --pipeline raw --model qwen3.5-9b
python scripts/run_eval.py --subset phase4_dev --pipeline rectify+orient --model qwen3.5-9b
python scripts/run_eval.py --subset docvqa --pipeline raw --model internvl3.5-8b
python scripts/run_eval.py --subset docvqa --pipeline rectify+orient --model internvl3.5-8b
python scripts/run_eval.py --subset phase4_dev --pipeline raw --model internvl3.5-8b
python scripts/run_eval.py --subset phase4_dev --pipeline rectify+orient --model internvl3.5-8b
python scripts/plot_results.py
```

The AI backup needs ONNX Runtime, a local Tesseract installation and two models downloaded once:

```bash
pip install onnxruntime
python scripts/get_docaligner.py
python scripts/get_orientation_model.py
python scripts/run_eval.py --subset full --pipeline rectify_ai+orient_ensemble
```

The two upper bounds of Table 5 use the registration: `scripts/oracle_warp.py` warps every photo onto its digital
image, and `run_eval.py --image-dir` runs the model on the warped photos; the perfect quarter turn applies the
registered turn to our rectified page. The two classifiers are stored in `bbl/preprocess/orientation/models/` and can
be retrained (needs scikit-learn) with `scripts/train_charshape.py`, `scripts/angle_labels.py --subset dev` and
`scripts/train_fusion.py`.

Every reported run is in [`results/`](results/) with its configuration, predictions and scores.

## Repository

```
bbl/
  data.py, prompts.py, vlm.py         WildDoc data, official prompts, the frozen models
  scoring.py, wilddoc_utils.py        official WildDoc metric (vendored) and a format-robust score
  preprocess/                         page detection, rectification, orientation, AI backup
  corrections.py                      benchmark corrections, applied only where stated
scripts/                              evaluation, training, analysis and figures
tests/                                unit and regression tests
configs/, data/subsets/               subset definitions
results/                              configuration, predictions and scores of every reported run
docs/                                 figures, method details and the development log
```

<details>
<summary><b>All corrections</b>, chained with <code>+</code> on the command line</summary>
<br>

| Name | What it does |
|:---|:---|
| `rectify` | Finds the page and warps it to a rectangle |
| `orient` | Turns the image by a quarter turn when the orientation evidence is strong |
| `crop` | Cuts the box around the detected page without warping; a control for the zoom effect of `rectify` |
| `rectify_a4` | As `rectify`, snapped to the A4 aspect ratio when the page looks like a full sheet |
| `rectify_ai` | As `rectify`; when no page is found, a neural corner detector proposes the corners (AI backup) |
| `orient_ai` | As `orient`; when the decision is not confident, Tesseract's reading direction decides (AI backup) |
| `orient_ensemble` | As `orient`; below probability 0.9 (0.95 without a page) the PP-LCNet classifier decides, then Tesseract (AI backup) |
| `orient_rules` | The rule-based cascade of three cues, revised with an axis gate |
| `orient_auto` | Asks a locally installed Tesseract for the orientation, with the rules as fallback (not classical) |
| `single_photo` | Optional correction with extra crop and curved-table checks for one difficult photo (not classical, see the [development log](docs/development.md#single-photo-correction)) |
| `scan`, `scan_ocr` | The full scan pipeline with photometric stages (measured, not used) |

The evaluated system is `rectify+orient`; with the AI backup it is `rectify_ai+orient_ensemble`.

</details>

## Citation

```bibtex
@misc{fixthephoto2026,
  title        = {Fix the Photo, Not the Model: Classical Page Rectification
                  and Orientation for Document Question Answering on Phone Photos},
  author       = {Ibrahimli, Javad and Karhan, Deniz},
  year         = {2026},
  howpublished = {\url{https://github.com/javadibrahimli/fix-the-photo}},
  note         = {Course project, Advanced Topics in Image Analysis}
}
```

<details>
<summary><b>References</b></summary>
<br>

| Topic | Reference |
|:---|:---|
| Benchmark | Wang et al., *WildDoc: How Far Are We from Achieving Comprehensive and Robust Document Understanding in the Wild?*, EMNLP 2025 |
| Models | Qwen Team, *Qwen2.5-VL Technical Report*, arXiv:2502.13923, 2025; Qwen Team, [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), 2026; Wang et al., *InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency*, arXiv:2508.18265, 2025 |
| Models in Figure 3 | Chen et al., *Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling* (InternVL2.5), arXiv:2412.05271, 2024; OpenAI, *GPT-4o System Card*, arXiv:2410.21276, 2024; Gemini Team, *Gemini 1.5: Unlocking multimodal understanding across millions of tokens of context*, arXiv:2403.05530, 2024 |
| Datasets | Mathew et al., *DocVQA*, WACV 2021; Masry et al., *ChartQA*, Findings of ACL 2022; Kim et al., *TableVQA-Bench*, arXiv:2404.19205, 2024 |
| Related work | Huang et al., *DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering*, [arXiv:2608.29037](https://arxiv.org/abs/2608.29037), 2026 |
| Binarisation | Sauvola and Pietikäinen, *Adaptive document image binarization*, Pattern Recognition, 2000 |
| Character features | Dalal and Triggs, *Histograms of oriented gradients for human detection*, CVPR 2005 |
| Degraded training text | Baird, *Document image defect models*, in Structured Document Image Analysis, Springer, 1992 |
| Layout and text axis | O'Gorman, *The document spectrum for page layout analysis*, IEEE TPAMI, 1993 |
| Up/down orientation | Caprari, *Algorithm for text page up/down orientation determination*, Pattern Recognition Letters, 2000; Aradhye, *A generic method for determining up/down orientation of text in roman and non-roman scripts*, Pattern Recognition, 2005 |
| OCR-based orientation | Unnikrishnan and Smith, *Combined script and page orientation estimation using the Tesseract OCR engine*, MOCR 2009 |
| AI backup | DocsaidLab, [DocAligner](https://github.com/DocsaidLab/DocAligner), Apache-2.0; Cui et al., *PP-LCNet: A Lightweight CPU Convolutional Neural Network*, arXiv:2109.15099, 2021; Smith, *An overview of the Tesseract OCR engine*, ICDAR 2007 |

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

@article{wang2025internvl35,
  title   = {InternVL3.5: Advancing Open-Source Multimodal Models in Versatility, Reasoning, and Efficiency},
  author  = {Wang, Weiyun and others},
  journal = {arXiv preprint arXiv:2508.18265},
  year    = {2025}
}

@article{chen2024internvl25,
  title   = {Expanding Performance Boundaries of Open-Source Multimodal Models with Model, Data, and Test-Time Scaling},
  author  = {Chen, Zhe and others},
  journal = {arXiv preprint arXiv:2412.05271},
  year    = {2024}
}

@article{huang2026docintent,
  title   = {DocIntent: Answerability-Guided Agentic Restoration for Real-World Document Visual Question Answering},
  author  = {Huang, Zihan and others},
  journal = {arXiv preprint arXiv:2608.29037},
  year    = {2026}
}

@inproceedings{mathew2021docvqa,
  title     = {DocVQA: A Dataset for VQA on Document Images},
  author    = {Mathew, Minesh and Karatzas, Dimosthenis and Jawahar, C. V.},
  booktitle = {Proceedings of WACV},
  year      = {2021}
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

## Acknowledgements

We thank Assoc. Prof. Dr. Volkan Müjdat Tiryaki for the course and the feedback on this project. The benchmark and its scoring code
come from the WildDoc authors (ByteDance), the models from the Qwen team and OpenGVLab, and the optional AI backup uses DocAligner,
PaddleOCR and Tesseract.

## License

Released under the [GPL-3.0 license](LICENSE), since the scoring code is derived from the GPL-3.0 WildDoc repository.
The datasets keep their own licenses; the example images in `docs/assets` are downscaled WildDoc photos for
illustration only.
