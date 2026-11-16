<div align="center">

# Fix the Photo Before Asking the Model

### Scan-app style document rectification for vision-language question answering on phone-captured charts and tables

[![Status](https://img.shields.io/badge/status-early%20development-orange?style=for-the-badge)](#roadmap)
[![Python](https://img.shields.io/badge/python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](pyproject.toml)
[![License](https://img.shields.io/badge/license-GPL--3.0-blue?style=for-the-badge)](LICENSE)
[![Tests](https://img.shields.io/github/actions/workflow/status/javadibrahimli/fix-the-photo/tests.yml?branch=main&label=tests&style=for-the-badge)](https://github.com/javadibrahimli/fix-the-photo/actions/workflows/tests.yml)

[![Model](https://img.shields.io/badge/model-Qwen2.5--VL--7B-6f42c1?style=flat-square)](https://huggingface.co/Qwen/Qwen2.5-VL-7B-Instruct)
[![Benchmark](https://img.shields.io/badge/benchmark-WildDoc-0a7bbb?style=flat-square)](https://huggingface.co/datasets/ByteDance/WildDoc)
[![Paper](https://img.shields.io/badge/WildDoc-arXiv%202505.11015-b31b1b?style=flat-square&logo=arxiv&logoColor=white)](https://arxiv.org/abs/2505.11015)
[![OpenCV](https://img.shields.io/badge/OpenCV-classical%20CV-5C3EE8?style=flat-square&logo=opencv&logoColor=white)](https://opencv.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.x-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)](https://pytorch.org/)

**Javad Ibrahimli** &nbsp;&middot;&nbsp; **Deniz Karhan**

*Advanced Topics in Image Analysis* (CRN 13500) &nbsp;&middot;&nbsp; Fall 2026-2027 &nbsp;&middot;&nbsp; Instructor: Volkan Müjdat Tiryaki

<br>

[![Proposal](https://img.shields.io/badge/Proposal-PDF-555555?style=for-the-badge)](docs/PROPOSAL.pdf)
[![Goals](https://img.shields.io/badge/Goals-2ea44f?style=for-the-badge)](#project-goals)
[![Approach](https://img.shields.io/badge/Approach-2ea44f?style=for-the-badge)](#approach)
[![Roadmap](https://img.shields.io/badge/Roadmap-2ea44f?style=for-the-badge)](#roadmap)
[![Baseline](https://img.shields.io/badge/Baseline-2ea44f?style=for-the-badge)](#baseline)
[![Contributing](https://img.shields.io/badge/Contributing-555555?style=for-the-badge)](CONTRIBUTING.md)

</div>

---

> **Project status**
>
> This project has just started. The evaluation harness and the baseline measurements are complete and
> verified. An executable [document preprocessing prototype](docs/preprocessing.md) and illustrated
> algorithm examples are available. Evaluation of the corrections with the frozen VLM and annotated
> corner measurements remain pending. Sections marked *planned* describe work that has not been done yet.

## The problem

People increasingly photograph a chart, a table or a report with their phone and ask an AI model about it.
The standard benchmarks for this task, however, contain almost only clean scans and born-digital images.

[WildDoc](https://arxiv.org/abs/2505.11015) (EMNLP 2025) printed the test documents of ChartQA and TableVQA and
photographed each one four times under real conditions: tilted angles, shadows, glare, creases, screens. Humans
still answer **97.2%** of the questions correctly on these photos, so the information is clearly visible. Every one
of the 20 evaluated models, however, drops sharply.

<div align="center">

**An example from WildDoc.** *What was the 4th most popular emotion?* &nbsp; Correct answer: **Inspired**

<table>
<tr>
<td align="center"><img src="docs/assets/example_clean.jpg" height="210" alt="Clean chart"></td>
<td align="center"><img src="docs/assets/example_photo_a.jpg" height="210" alt="Photo of the printed chart, upside down and tilted"></td>
<td align="center"><img src="docs/assets/example_photo_b.jpg" height="210" alt="Photo of the printed chart, upside down and bent"></td>
<td align="center"><img src="docs/assets/example_photo_c.jpg" height="210" alt="Photo of the chart on a screen"></td>
</tr>
<tr>
<td align="center"><sub>Clean image</sub></td>
<td align="center"><sub>Photo: upside down, tilted</sub></td>
<td align="center"><sub>Photo: upside down, bent</sub></td>
<td align="center"><sub>Photo: screen, frontal</sub></td>
</tr>
<tr>
<td align="center"><b>Inspired</b><br><sub>correct</sub></td>
<td align="center"><b>Connected</b><br><sub>wrong</sub></td>
<td align="center"><b>Connected</b><br><sub>wrong</sub></td>
<td align="center"><b>Inspired</b><br><sub>correct</sub></td>
</tr>
</table>

<sub>Answers of Qwen2.5-VL-7B in our baseline. The information is visible in every photo; the model fails when the page
is upside down or distorted. Images: WildDoc (ByteDance, academic use); chart originally by Pew Research Center, via ChartQA.</sub>

</div>

<div align="center">

| Qwen2.5-VL-7B | Clean image | Phone photo | Loss |
|:---|:---:|:---:|:---:|
| ChartQA | 87.6 | 64.8 | **-22.8** |
| TableVQA | 75.9 | 57.2 | **-18.7** |

<sub>Accuracy in %, as reported in the WildDoc paper.</sub>

</div>

A scanner app such as Adobe Scan solves much of this for human readers: it finds the page, flattens it and
straightens it. Nobody has measured what the same, simple processing does for an AI model.

## Project goals

<div align="center">

*Our aim is to establish, with our own measurements, that the problem is real,*<br>
*and then to prove how much classical rectification actually solves it.*

</div>

<br>

<table>
<tr>
<th width="50%">Part 1 &nbsp;&middot;&nbsp; Is the problem real?</th>
<th width="50%">Part 2 &nbsp;&middot;&nbsp; How well do the methods work?</th>
</tr>
<tr>
<td valign="top">

**Claim.** Vision-language models lose a large share of their accuracy on phone photos of charts and tables,
even though the information is still visible.

**How we test it.** We reproduce the WildDoc measurements independently: our own setup, the official metric, the
clean original image of every question as an upper bound, and a check that our harness changes nothing by itself.

**What counts as proof.** Clean-image scores that match the paper, a scorer that reproduces the published numbers,
and a large, statistically clear gap between clean images and photos.

</td>
<td valign="top">

**Claim.** A simple, fully classical scan-app pipeline (find the page, flatten it, straighten it) recovers a
measurable part of that loss, without changing the model.

**How we test it.** Every method is run on the same 2,000 photos and compared photo by photo with the uncorrected
images, alongside a crop-only control that separates geometry from zoom.

**What counts as proof.** A gain whose confidence interval excludes zero, a low harm rate, and an explanation of
where and why the method fails.

</td>
</tr>
<tr>
<td align="center"><img src="https://img.shields.io/badge/-confirmed%20on%20our%20baseline-2ea44f?style=flat-square" alt="confirmed"></td>
<td align="center"><img src="https://img.shields.io/badge/-next-dbab09?style=flat-square" alt="next"></td>
</tr>
</table>

Part 1 is answered by the [baseline](#baseline): on our subset ChartQA falls from 88.3 to 56.1 and TableVQA from
77.5 to 55.5 when the same documents are photographed. Part 2 is the main work of the project.

### Research questions

| | Part | Question |
|:---:|:---:|:---|
| **RQ0** | 1 | Is the accuracy loss on phone photos real and reproducible with our own setup, and how much of it is a reading error rather than an answer-format error? |
| **RQ1** | 2 | How much of the accuracy and consistency lost on WildDoc photos does scan-app style rectification recover for an open VLM? |
| **RQ2** | 2 | Which part of the gain comes from correcting the geometry, and which part simply from cropping and zooming in on the page? |
| **RQ3** | 2 | When does rectification fail or hurt: crumpled paper, pages without a detectable outline, screen photos? |
| **RQ4** | 2 | How close does a fully classical pipeline come to a commercial scanner app? *(extension)* |

### What we will deliver

<table>
<tr>
<td width="50%" valign="top">

**A rectification module**

A stand-alone, fully classical "photo to scanned page" pipeline built from edge detection, morphology, contour
analysis and homography. Usable on its own, independent of any model.

</td>
<td width="50%" valign="top">

**A measurement**

A careful, statistically tested answer to RQ1-RQ3 on 2,000 real phone photos, including the cases where
rectification does not help. Negative results are reported as findings, not hidden.

</td>
</tr>
<tr>
<td width="50%" valign="top">

**An evaluation harness**

Reusable tooling that tests any image correction on WildDoc with the official metric, paired comparisons and
confidence intervals. Adding a new idea takes one file.

</td>
<td width="50%" valign="top">

**Annotated page corners**

Hand-marked page corners for a set of WildDoc photos, so that page detection can be measured directly and
compared by others.

</td>
</tr>
</table>

### Design principles

- **The model stays frozen.** Only its input changes, so every difference is caused by the image processing.
- **When in doubt, do nothing.** If the page cannot be found reliably, the photo is passed through unchanged. A
  wrong warp can destroy a chart.
- **Every comparison is paired.** All runs use the same 2,000 photos, and statistics are computed on the same
  photo before and after.
- **Every number is traceable.** Each run records its configuration and the exact code version that produced it.

## Approach

```mermaid
flowchart LR
    A[Phone photo] --> B[Page detection<br/><sub>edges, contours,<br/>colour fallback</sub>]
    B --> C{Reliable<br/>quadrilateral?}
    C -- yes --> D[Perspective warp<br/><sub>homography to A4<br/>or page aspect</sub>]
    D --> E[Orientation<br/><sub>90 / 180 degrees</sub>]
    C -- no --> F[Leave unchanged<br/><sub>and log why</sub>]
    E --> G[Frozen VLM]
    F --> G
    G --> H[Answer]
```

| Step | Technique |
|:---|:---|
| Page detection | Gaussian smoothing, Canny edges, morphological closing, contour and polygon approximation; colour-based paper segmentation as a fallback |
| Sanity checks | Convexity, area share, corner angles; otherwise the photo is left unchanged |
| Perspective warp | Homography to an upright page, either A4 proportions or the aspect ratio of the detected quadrilateral |
| Orientation | Dominant text and axis-line directions (Hough transform, projection profiles) |

> **Why a crop-only control**
>
> Rectification also crops away the background, so the chart occupies more of the model's input resolution. Every
> rectification result is therefore compared with a **crop-only control** that cuts the same region without
> correcting perspective. This separates the effect of geometry from the effect of zoom (RQ2).

## Document preprocessing prototype

The complete implementation for review and grading is in
[`src/document_preprocessing.py`](src/document_preprocessing.py). Separate functions implement page
detection, corner refinement, perspective correction, reading orientation, deskew and conditional enhancement.

The documented visual test set is the **10 real phone photographs in `WildDoc_preview`**.
[View all ten inputs and their processed results](docs/assets/preprocessing/README.md), or read the
[algorithm walkthrough](docs/preprocessing.md). Every case includes actual before/after views at each
step, an all-steps panel, color and binary outputs, and an execution record. Applied and skipped steps
are reported separately. Synthetic images are not used in this documentation gallery.

```bash
python -m pip install -r requirements-preprocess.txt
python src/document_preprocessing.py --demo \
  --input ../WildDoc-Datasets/WildDoc_preview \
  --output results/preprocessing_preview/preview_10 \
  --assets docs/assets/preprocessing --orientation auto
```

The color result is intended for Qwen; binary output is a separate text branch. The optional `auto`
orientation mode uses installed Tesseract and is a hybrid variant. The `geometry` mode remains purely
classical. See the [Git workflow](docs/GIT_WORKFLOW.md) for branch-specific update commands.

## Ten real phone-photo preprocessing tests

Illumination uses only a mild automatic global exposure adjustment. It retains chart texture and local shadows; spatial shadow removal and additional local contrast adjustment are disabled.

All ten photos have accepted page boundaries and perspective correction in this run. Boundary flattening was applied to 8/10 photos; the remaining fits were rejected by the distortion checks. Accepted detections still require visual inspection.

The current prototype detects page boundaries, corrects perspective and reading direction,
removes the surrounding background, and conditionally flattens smooth boundary curvature.
Each example links to every algorithm's actual before/after view. Internal creases can remain;
these visual tests do not establish corner accuracy or Qwen accuracy improvements.

**ChartQA-test_human-1-0** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-0/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-0](docs/assets/preprocessing/cases/ChartQA-test_human-1-0/comparison.jpg)

**ChartQA-test_human-1-2** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-2/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-2](docs/assets/preprocessing/cases/ChartQA-test_human-1-2/comparison.jpg)

**ChartQA-test_human-1-4** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-4/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-4](docs/assets/preprocessing/cases/ChartQA-test_human-1-4/comparison.jpg)

**ChartQA-test_human-1-6** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-6/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-6](docs/assets/preprocessing/cases/ChartQA-test_human-1-6/comparison.jpg)

**ChartQA-test_human-1-8** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-8/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-8](docs/assets/preprocessing/cases/ChartQA-test_human-1-8/comparison.jpg)

**ChartQA-test_human-1-10** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-10/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-10](docs/assets/preprocessing/cases/ChartQA-test_human-1-10/comparison.jpg)

**ChartQA-test_human-1-12** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-12/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-12](docs/assets/preprocessing/cases/ChartQA-test_human-1-12/comparison.jpg)

**ChartQA-test_human-1-14** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-14/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-14](docs/assets/preprocessing/cases/ChartQA-test_human-1-14/comparison.jpg)

**ChartQA-test_human-1-16** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-16/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-16](docs/assets/preprocessing/cases/ChartQA-test_human-1-16/comparison.jpg)

**ChartQA-test_human-1-18** · [All preprocessing steps](docs/assets/preprocessing/cases/ChartQA-test_human-1-18/README.md)

![Raw photograph and final scan: ChartQA-test_human-1-18](docs/assets/preprocessing/cases/ChartQA-test_human-1-18/comparison.jpg)

Photos: WildDoc / ChartQA (ByteDance, academic use). Original chart publishers: Our World in Data and Pew Research Center; individual credits and source hashes are in the [test gallery](docs/assets/preprocessing/README.md).

## Roadmap

| Phase | Work | Status |
|:---:|:---|:---:|
| **1** | Project scaffold, data pipeline, fixed 2,000-photo subset | ![done](https://img.shields.io/badge/-done-2ea44f?style=flat-square) |
| **2** | Evaluation harness, official scoring, statistics; baseline runs | ![done](https://img.shields.io/badge/-done-2ea44f?style=flat-square) |
| **3** | [Rectification prototype](docs/preprocessing.md): page detection, warp, orientation | ![prototype](https://img.shields.io/badge/-prototype-blue?style=flat-square) |
| **4** | Visual inspection tool and hand-annotated page corners | ![planned](https://img.shields.io/badge/-planned-lightgrey?style=flat-square) |
| **5** | Main experiments: crop-only, rectify (A4 and page aspect), orientation | ![planned](https://img.shields.io/badge/-planned-lightgrey?style=flat-square) |
| **6** | Failure analysis and comparison with Adobe Scan | ![planned](https://img.shields.io/badge/-planned-lightgrey?style=flat-square) |
| **7** | Second model (InternVL3.5-8B) | ![optional](https://img.shields.io/badge/-optional-lightgrey?style=flat-square) |
| **8** | Report, presentation, public release | ![planned](https://img.shields.io/badge/-planned-lightgrey?style=flat-square) |
| **9** | Mobile app integration: run the rectification pipeline on-device, so a photo is corrected on the phone before it is sent to the model | ![nice to have](https://img.shields.io/badge/-nice%20to%20have-8957e5?style=flat-square) |

## Baseline

Before testing any correction we measured the starting point on our 2,000-photo subset, and checked that the
measurement itself can be trusted.

<div align="center">

| Qwen2.5-VL-7B, our subset | Clean image | Phone photo | Loss | Consistency |
|:---|:---:|:---:|:---:|:---:|
| ChartQA | 88.3 | 56.1 | **-32.2** | 33.7 |
| TableVQA | 77.5 | 55.5 | **-22.0** | 31.0 |

<sub>Accuracy in %. Consistency: share of questions answered correctly on all four photos of the same document.</sub>

</div>

### Reliability of our scores

| Check | Result | |
|:---|:---|:---:|
| Our scorer on the official 72B predictions | ChartQA 66.29, TableVQA 64.87 (paper: 66.5, 64.8) | ![match](https://img.shields.io/badge/-match-2ea44f?style=flat-square) |
| Clean images, our setup vs. paper | ChartQA 88.3 vs. 87.6, TableVQA 77.5 vs. 75.9 | ![match](https://img.shields.io/badge/-match-2ea44f?style=flat-square) |
| Harness changes nothing by itself (`identity` vs. `raw`) | 2,000 of 2,000 answers identical | ![match](https://img.shields.io/badge/-match-2ea44f?style=flat-square) |
| TableVQA on photos | 55.5 (95% CI 49.9-60.5) vs. 57.2 in the paper | ![match](https://img.shields.io/badge/-match-2ea44f?style=flat-square) |
| ChartQA on photos | 56.1 (95% CI 51.7-60.4) vs. 64.8 in the paper | ![explained](https://img.shields.io/badge/-explained-dbab09?style=flat-square) |
| Four distinct photos per question | TableVQA: yes. ChartQA: capture 3 is a byte-identical copy of capture 1 for every question | ![dataset issue](https://img.shields.io/badge/-dataset%20issue-dbab09?style=flat-square) |

> **Finding: part of the drop is an answer-format error**
>
> On photos the 7B model appends a
> `%` sign to 17.8% of its ChartQA answers, against 3.3% on clean images. The official metric reads `62%` as 0.62,
> so a correctly read value of 62 is scored as wrong. Ignoring a trailing `%` raises ChartQA on photos from 56.1 to
> **67.1**. Together with our subset being about 3 points harder than the full benchmark (the official 72B
> predictions score 63.5 on it against 66.3 overall), this explains the gap to the paper. We report both the
> official score and a format-robust score, so that a correction that improves reading can be told apart from one
> that only changes the answer format.

> **Dataset issue: duplicate ChartQA captures**
>
> In the released dataset, the third
> capture of every ChartQA question is a byte-identical copy of the first one (2,500 of 2,500 questions; none in
> TableVQA). The official 72B predictions give identical answers for these two captures in 100% of the cases, so the
> published results were computed on the same data. ChartQA consistency is therefore measured over three distinct
> photos, and our 2,000-photo subset contains 1,700 distinct photos. We keep the official setup for comparability
> and additionally report results with the duplicate removed.

<details>
<summary><b>Per-subset accuracy</b></summary>
<br>

| Subset | Clean image | Phone photo |
|:---|:---:|:---:|
| ChartQA / augmented | 97.3 | 65.5 |
| ChartQA / human | 79.3 | 46.7 |
| TableVQA / fintabnetqa | 100.0 | 62.5 |
| TableVQA / vtabfact | 78.0 | 65.0 |
| TableVQA / vwtq | 64.0 | 45.0 |
| TableVQA / vwtq_syn | 68.0 | 49.5 |

TableVQA accuracy is the mean over its four subsets, as in the official metric. Accuracy also varies across the
captures of the same question (ChartQA 49.7 to 63.3, TableVQA 45.0 to 67.5), which is why all comparisons are
paired and confidence intervals resample whole questions.

</details>

<details>
<summary><b>Deviations from the official evaluation setup</b></summary>
<br>

| Setting | Official (VLMEvalKit) | Ours | Reason |
|:---|:---|:---|:---|
| `max_pixels` | 16384 x 28 x 28 (12.8 MP) | 4096 x 28 x 28 (3.2 MP) | Without flash-attention a 9.4 MP photo needs 52 GB and 409 s on a 24 GB RTX 4090; at 3.2 MP the worst case is 20.1 GB and 2.2 s. Affects 9.2% of the photos. |
| DocVQA answers | not unpacked in the official repo | unpacked, as in VLMEvalKit | The official repo compares against the string form of the answer list. DocVQA is not part of this study. |
| Evaluation set | full benchmark | 2,000-photo stratified subset | Compute budget; every run uses the same photos. |

Every run stores its configuration, including `max_pixels` and the git commit, in `results/<subset>/<run>/config.json`.

</details>

<details>
<summary><b>How results are compared</b></summary>
<br>

Each correction is reported against the uncorrected photos (`raw`) with:

| Metric | Meaning |
|:---|:---|
| Accuracy delta | Change in accuracy, with a 95% bootstrap confidence interval over whole questions |
| Gap recovery | `(Acc_corrected - Acc_raw) / (Acc_clean - Acc_raw)`: share of the photo-induced loss that is recovered |
| Harm rate | Share of photos answered correctly before the correction and wrongly after it |
| McNemar's test | Significance of the paired per-photo changes |
| Corner error | Distance between detected and hand-annotated page corners *(planned)* |
| Run time | Milliseconds per image |

</details>

<details>
<summary><b>How the clean images are matched to the photos</b></summary>
<br>

A WildDoc index has the form `<benchmark>-<subset>-<capture>-<qid>`. The `qid` is the row of the question in the
original test set: the row of the HuggingFace ChartQA test parquet for ChartQA, and the row of the TableVQA-Bench
subset parquet plus a fixed offset for TableVQA (fintabnetqa 0, vtabfact 250, vwtq_syn 500, vwtq 750). With this
mapping the question and answer text agree for 100% of the rows.

</details>

## Team

<div align="center">

**Javad Ibrahimli** &nbsp;&middot;&nbsp; **Deniz Karhan**

</div>

## License and citation

Released under the [GPL-3.0 license](LICENSE), since the scoring code is derived from the GPL-3.0 WildDoc
repository. The datasets keep their own licenses.

<details>
<summary><b>BibTeX for the works this project builds on</b></summary>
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

<div align="center">
<br>
<sub>Advanced Topics in Image Analysis &middot; Fall 2026-2027</sub>
</div>
