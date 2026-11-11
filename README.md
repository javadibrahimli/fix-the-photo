# Fix the Photo Before Asking the Model

**Scan-app style document rectification for vision-language question answering on phone-captured charts and tables.**

Javad Ibrahimli, Deniz Karhan
Course project, *Advanced Topics in Image Analysis* (CRN 13500), Fall 2026-2027. Instructor: Volkan Müjdat Tiryaki.

---

People increasingly photograph a chart or a table with their phone and ask a vision-language model (VLM) about it.
On the [WildDoc](https://arxiv.org/abs/2505.11015) benchmark, which re-photographs the ChartQA and TableVQA test
documents under real conditions, humans still answer almost as well as on the clean scans, while every evaluated
model drops sharply.

This project asks a simple question: **how much of that loss can be recovered by doing what a scanner app does
before the image reaches the model?** We find the page's four corners, warp it to a flat page, and give the result
to a frozen VLM. The model is never fine-tuned; only its input changes.

| | |
|---|---|
| Model | Qwen2.5-VL-7B-Instruct, frozen, greedy decoding |
| Benchmark | WildDoc, ChartQA and TableVQA subsets, 4 photos per question |
| Evaluation subset | 500 questions x 4 captures = 2,000 photos, fixed seed |
| Metrics | Official WildDoc accuracy and consistency, plus paired statistics |
| Status | Evaluation harness and baseline complete; rectification in development |

## Contents

- [Method](#method)
- [Experiments](#experiments)
- [Baseline results](#baseline-results)
- [Reliability of our scores](#reliability-of-our-scores)
- [Getting started](#getting-started)
- [Reproducing the results](#reproducing-the-results)
- [Repository layout](#repository-layout)
- [License and citation](#license-and-citation)

## Method

```
                  +---------------------- rectification ----------------------+
 phone photo ---> | page detection -> sanity checks -> perspective -> orient.  | ---> frozen VLM ---> answer
                  |                       |               warp                |
                  |                       +-- fail: leave the photo unchanged |
                  +-----------------------------------------------------------+
```

1. **Page detection.** Gaussian smoothing, Canny edges, morphological closing, contour extraction and polygon
   approximation to find a page quadrilateral. A colour-based paper segmentation (white paper against the
   background) is used when the edge-based search fails.
2. **Sanity checks.** The quadrilateral must be convex, cover a reasonable share of the image and have plausible
   angles. Otherwise the photo is passed through unchanged and the reason is logged. A wrong warp can destroy a
   chart, so the method prefers doing nothing over guessing.
3. **Perspective warp.** A homography maps the four corners to an upright rectangle, either A4 proportions or the
   aspect ratio of the detected quadrilateral (screens are not A4).
4. **Orientation.** Pages photographed sideways or upside down are rotated by 90 or 180 degrees, based on the
   dominant text and axis-line directions.

Everything is classical image processing (edges, morphology, contours, Hough transform, geometric
transformations). There is no learned component in the main pipeline.

Rectification also crops away the background, so the chart occupies more of the model's input resolution. To
separate the effect of geometry from the effect of zoom, every rectification result is compared with a
**crop-only** control that cuts the same region without correcting perspective.

## Experiments

| ID | Run | Question | Status |
|---|---|---|---|
| E0 | `raw`, `clean`, `identity` | Where do we start, and does the harness change anything by itself? | done |
| E1 | `crop` | How much does cropping to the page alone recover? | planned |
| E2 | `rectify_a4` | How much does full rectification recover? (main result) | planned |
| E3 | `rectify_quad` | Does forcing A4 proportions hurt screen photos? | planned |
| E4 | `rectify + orient` | Do rotated captures benefit from orientation correction? | planned |
| E5 | Adobe Scan, 30-50 photos | How close is the classical pipeline to a commercial scanner app? | planned |
| E6 | InternVL3.5-8B | Do the findings hold for a second model? | optional |

Each run is reported against `raw` with:

- **Accuracy delta** with a 95% bootstrap confidence interval (resampling whole questions, so the four captures stay together).
- **Gap recovery** `(Acc_x - Acc_raw) / (Acc_clean - Acc_raw)`: the share of the photo-induced loss that is recovered.
- **Harm rate**: photos answered correctly before the correction and wrongly after it.
- **McNemar's test** on the paired per-photo outcomes.
- **Corner error** against hand-annotated page corners, and run time per image.

## Baseline results

Qwen2.5-VL-7B on the 2,000-photo subset (experiment E0).

| Benchmark | Clean image | Phone photo | Loss | Consistency (photos) |
|---|---:|---:|---:|---:|
| ChartQA | 88.3 | 56.1 | -32.2 | 33.7 |
| TableVQA | 77.5 | 55.5 | -22.0 | 31.0 |

Accuracy in %. *Clean image* is the original ChartQA / TableVQA-Bench image of the same question.
*Consistency* is the share of questions answered correctly on all four photos of the same document.

<details>
<summary>Per-subset accuracy</summary>

| Subset | Clean image | Phone photo |
|---|---:|---:|
| ChartQA / augmented | 97.3 | 65.5 |
| ChartQA / human | 79.3 | 46.7 |
| TableVQA / fintabnetqa | 100.0 | 62.5 |
| TableVQA / vtabfact | 78.0 | 65.0 |
| TableVQA / vwtq | 64.0 | 45.0 |
| TableVQA / vwtq_syn | 68.0 | 49.5 |

TableVQA accuracy is the mean over its four subsets, as in the official metric.
</details>

## Reliability of our scores

Before measuring any correction we checked that our numbers can be trusted, at four levels.

**1. The scorer matches the official metric.** Our scoring code is a port of the official WildDoc
`calculate_metric.py`. Applied to the official Qwen2.5-VL-72B predictions released with the benchmark, it
reproduces the published scores:

| Benchmark | Our scorer | WildDoc paper |
|---|---:|---:|
| ChartQA | 66.29 | 66.5 |
| TableVQA | 64.87 | 64.8 |

This check runs as an automated test (`tests/test_scoring.py`) on every push.

**2. Clean images reproduce the paper.** On the original images our setup gives 88.3 (ChartQA) and 77.5 (TableVQA)
against 87.6 and 75.9 reported for the same model, so the model, prompts and decoding are set up correctly.

**3. The harness does not change the answers.** The `identity` run sends every photo through the full
preprocessing path without modifying it. It produces exactly the same answer as `raw` for all 2,000 photos, so
any difference measured later comes from the correction itself.

**4. Photo results, and where they differ.** TableVQA on photos (55.5, 95% CI 49.9-60.5) agrees with the paper
(57.2). ChartQA on photos (56.1, 95% CI 51.7-60.4) is lower than the reported 64.8. We traced this to two causes:

- *Our subset is somewhat harder than the full benchmark.* The official 72B predictions score 63.5 on our subset
  against 66.3 on the full set, which accounts for about 3 points.
- *A formatting artefact in the answers.* On photos the 7B model appends a `%` sign to 17.8% of its ChartQA
  answers, compared with 3.3% on clean images. The official metric reads `62%` as 0.62, so a correctly read value
  of 62 is scored as wrong. Ignoring a trailing `%` raises ChartQA on photos from 56.1 to 67.1.

Part of the drop on photographs is therefore not a reading error but an answer-format error. We keep the
official metric for comparability with the paper, and additionally report a format-robust score that ignores a
trailing `%`, so that a correction which improves the model's reading can be told apart from one that only
changes its answer format.

The four photos of a question are taken under different conditions, and accuracy varies across them
(ChartQA 49.7 to 63.3, TableVQA 45.0 to 67.5 depending on the capture). This is why all comparisons are paired
on the same photos and the confidence intervals resample whole questions.

### Deviations from the official setup

| Setting | Official (VLMEvalKit) | Ours | Reason |
|---|---|---|---|
| `max_pixels` | 16384 x 28 x 28 (12.8 MP) | 4096 x 28 x 28 (3.2 MP) | Without flash-attention a 9.4 MP photo needs 52 GB and 409 s on a 24 GB RTX 4090; at 3.2 MP the worst case is 20.1 GB and 2.2 s. Affects 9.2% of the subset's photos. |
| DocVQA answers | not unpacked in the official repo | unpacked, as in VLMEvalKit | The official repo compares against the string form of the answer list (DocVQA 23.8 instead of 81.3 on the 72B predictions). DocVQA is not part of our study. |
| Evaluation set | full benchmark | 2,000-photo stratified subset | Compute budget; every run uses the same photos. |

Every run stores its full configuration, including `max_pixels` and the git commit, in `results/<subset>/<run>/config.json`.

## Getting started

Requirements: Python 3.10 or newer and an NVIDIA GPU with 24 GB of memory for the model runs. The scoring code
and tests run on CPU.

```bash
git clone --recurse-submodules <repo-url>
cd BBL-588
pip install -r requirements-dev.txt
python -m pytest -q
```

## Reproducing the results

**1. Download the data** (about 9 GB for WildDoc and 0.2 GB for the clean images).

```bash
python -c "from huggingface_hub import snapshot_download as d; d('ByteDance/WildDoc', repo_type='dataset', local_dir='data/wilddoc')"
python -c "from huggingface_hub import snapshot_download as d; d('HuggingFaceM4/ChartQA', repo_type='dataset', local_dir='data/clean/chartqa', allow_patterns=['data/test-*']); d('terryoo/TableVQA-Bench', repo_type='dataset', local_dir='data/clean/tablevqa')"
```

**2. Build the evaluation subset** and extract its photos and clean images.

```bash
python scripts/make_subset.py configs/subset_main.json
```

**3. Run the model.** Runs are resumable: an interrupted run continues where it stopped.

```bash
python scripts/run_eval.py --subset main --pipeline raw                  # photos as captured
python scripts/run_eval.py --subset main --pipeline raw --source clean   # clean upper bound
python scripts/run_eval.py --subset main --pipeline identity             # harness check
```

A run of 2,000 photos takes about one to two hours on an RTX 4090. To run a list of experiments overnight and stop
at a fixed time:

```bash
python scripts/run_queue.py configs/night_queue.txt --stop-at 07:30
```

**4. Compare** a run with the baseline.

```bash
python scripts/compare.py --subset main --runs identity
```

The comparison table is written to `results/main/comparison.csv`.

### How the clean images are matched

A WildDoc index has the form `<benchmark>-<subset>-<capture>-<qid>`. The `qid` is the row of the question in the
original test set: the row of the HuggingFace ChartQA test parquet for ChartQA, and the row of the TableVQA-Bench
subset parquet plus a fixed offset for TableVQA (fintabnetqa 0, vtabfact 250, vwtq_syn 500, vwtq 750). With this
mapping the question and the answer text agree for 100% of the rows.

## Repository layout

```
bbl/                        Python package
  data.py                   WildDoc index, evaluation subsets, image extraction
  prompts.py                benchmark prompts, verbatim from VLMEvalKit
  vlm.py                    Qwen2.5-VL-7B wrapper
  scoring.py                official WildDoc metrics with per-photo correctness
  wilddoc_utils.py          metric helpers vendored from the official WildDoc repo
  preprocess/               corrections, registered by name and chained with "+"
configs/                    evaluation subset and experiment queue
scripts/                    make_subset, run_eval, run_queue, compare
tests/                      CPU tests for the scoring code
results/<subset>/<run>/     config.json, predictions.jsonl, scored.csv, summary.csv
data/subsets/               which WildDoc rows form each subset (images are not included)
docs/                       project proposal, later the report and slides
third_party/wilddoc_official/   official WildDoc repository (git submodule)
```

WildDoc is released for academic use only. Its images are not redistributed here; the commands above download
them from the original source.

See [CONTRIBUTING.md](CONTRIBUTING.md) for the development workflow.

## License and citation

The code is released under the GPL-3.0 license, since the scoring code is derived from the GPL-3.0 WildDoc
repository. The datasets keep their own licenses.

This project builds on the following works:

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
