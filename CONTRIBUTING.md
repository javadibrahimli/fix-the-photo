# Contributing

This document describes how we work on the repository: setting up, branching, adding a correction, running
experiments and reviewing each other's work. It is written for the two project members now and for outside
contributors once the repository is public.

## Contents

- [Setup](#setup)
- [Branches](#branches)
- [Commits](#commits)
- [Pull requests and review](#pull-requests-and-review)
- [Adding a correction](#adding-a-correction)
- [Running experiments](#running-experiments)
- [Committing results](#committing-results)
- [Code style and tests](#code-style-and-tests)
- [What must never be committed](#what-must-never-be-committed)

## Setup

```bash
git clone --recurse-submodules <repo-url>
cd BBL-588
pip install -r requirements-dev.txt
python -m pytest -q
```

If you cloned without `--recurse-submodules`, run `git submodule update --init` once. The scoring code and the
tests run on CPU; running the model needs an NVIDIA GPU with 24 GB of memory.

Then download the data (about 9 GB) and build the evaluation subset. Data, images and model weights stay on each
machine; they are not part of the repository.

```bash
python -c "from huggingface_hub import snapshot_download as d; d('ByteDance/WildDoc', repo_type='dataset', local_dir='data/wilddoc')"
python -c "from huggingface_hub import snapshot_download as d; d('HuggingFaceM4/ChartQA', repo_type='dataset', local_dir='data/clean/chartqa', allow_patterns=['data/test-*']); d('terryoo/TableVQA-Bench', repo_type='dataset', local_dir='data/clean/tablevqa')"
python scripts/make_subset.py configs/subset_main.json
```

To reproduce the baseline:

```bash
python scripts/run_eval.py --subset main --pipeline raw                  # photos as captured
python scripts/run_eval.py --subset main --pipeline raw --source clean   # clean upper bound
python scripts/run_eval.py --subset main --pipeline identity             # harness check
python scripts/compare.py  --subset main --runs identity
```

## Branches

- `main` must always run and pass the tests. Nobody commits to it directly.
- Every piece of work gets its own branch, created from an up-to-date `main`:

| Prefix | Use | Example |
|---|---|---|
| `feature/` | new code, such as a correction or a tool | `feature/rectify` |
| `exp/` | an experiment and its results | `exp/crop-vs-rectify` |
| `fix/` | a bug fix | `fix/percent-score` |
| `docs/` | README, report, slides | `docs/report-draft` |

- Keep branches short-lived. If `main` moves on, rebase or merge it into your branch before opening the pull
  request.

## Commits

- One logical change per commit. Code changes and result files go in separate commits.
- The subject line is in English, in the imperative mood and at most 72 characters:
  `Add colour-based page segmentation fallback`, not `fixed stuff`.
- Use the body to explain *why* when it is not obvious from the change.

## Pull requests and review

- Every change reaches `main` through a pull request. The other project member reviews and merges it.
- Keep a pull request to one correction, one experiment or one fix. Small pull requests get reviewed quickly
  and properly.
- Fill in the pull request template. For experiments, paste the output of `scripts/compare.py` and name the
  commit the runs were made with.
- The reviewer checks that:
  - the tests pass (CI runs them automatically),
  - a new correction leaves the image unchanged when it cannot act safely,
  - reported numbers come from committed code (`git_dirty` is `false` in the run's `config.json`),
  - no data, images or secrets are included.
- Use GitHub issues to plan and divide work: one issue per correction or experiment, assigned to one person.
  The issue templates under `.github/ISSUE_TEMPLATE/` cover both.

## Adding a correction

A correction is a function from an RGB `uint8` image to an RGB `uint8` image. It lives in its own file under
`bbl/preprocess/` and is registered by name:

```python
# bbl/preprocess/rectify.py
import numpy as np

from . import register


@register("rectify")
def rectify(img: np.ndarray, info: dict) -> np.ndarray:
    corners = find_page(img)
    if corners is None:
        info["skipped"] = "no page quadrilateral found"
        return img
    info["corners"] = corners.tolist()
    return warp_to_page(img, corners)
```

Then import the module at the bottom of `bbl/preprocess/__init__.py` so that it is registered.

Rules:

1. **When in doubt, do nothing.** If the correction cannot act reliably, it returns the input unchanged and
   writes the reason into `info`. A wrong correction is worse than none.
2. **Record what happened.** Anything written into `info` (corners found, method used, reason for skipping) is
   stored per photo in `predictions.jsonl` and is what later analysis is built on.
3. **Be deterministic.** The same input must always give the same output. Fix any random seed.
4. **Test it.** Add a test in `tests/`, for example a synthetic page with known corners that the correction must
   recover.

Corrections are chained with `+` on the command line, for example `--pipeline rectify+orient`.

## Running experiments

1. **Commit the code first.** Each run records the git commit and whether the working tree had uncommitted
   changes in `config.json`. Exploratory runs on uncommitted code are fine, but numbers that go into the report
   must come from a committed state.
2. **Use the fixed subset.** All reported results use `--subset main`, so that every run is evaluated on the
   same 2,000 photos and comparisons are paired.
3. **Run.** Either directly:

   ```bash
   python scripts/run_eval.py --subset main --pipeline rectify
   ```

   or add the argument line to `configs/night_queue.txt` and run the queue overnight:

   ```bash
   python scripts/run_queue.py configs/night_queue.txt --stop-at 07:30
   ```

   Runs are resumable. Stopping a run loses nothing; starting it again continues where it stopped.
4. **Share the GPU considerately.** A run occupies up to 20 GB of GPU memory for one to two hours. Prefer the
   overnight queue for full runs and use `--limit` for quick checks during the day.
5. **Compare** against the baseline and the controls:

   ```bash
   python scripts/compare.py --subset main --runs crop rectify
   ```

   Report a correction together with its crop-only control. Otherwise a gain from zooming in cannot be told
   apart from a gain from correcting the geometry.

## Committing results

Commit the complete run folder `results/<subset>/<run>/`:

| File | Content |
|---|---|
| `config.json` | arguments, model, `max_pixels`, git commit |
| `predictions.jsonl` | model answer, run time and correction log for every photo |
| `scored.csv` | per-photo correctness |
| `summary.csv` | accuracy and consistency per benchmark |

These files are small. Committing them means that nobody has to repeat a run to look at its results, and every
number in the report can be traced back to the run that produced it.

Do not edit result files by hand. If a run was wrong, fix the code and run it again under a new name.

## Code style and tests

- Python 3.10 or newer, PEP 8, four-space indentation, type hints on public functions.
- Match the style of the surrounding code; keep comments for the reasons behind non-obvious choices.
- Run `python -m pytest -q` before pushing. The tests run on CPU in a few seconds and must not need the GPU, the
  model or the downloaded dataset (the scoring test uses the official 72B output in the submodule).
- Do not change `bbl/scoring.py` or `bbl/wilddoc_utils.py` without a test showing that the official scores are
  still reproduced.

## What must never be committed

- **WildDoc images or parquet files, or the clean source images.** WildDoc is licensed for academic use only and
  may not be redistributed. The `.gitignore` covers the `data/` folders; do not force-add them. The only
  exception is a handful of downscaled example images in `docs/assets/` that illustrate the README, each
  credited to WildDoc and the original chart source.
- **Model weights.** They are downloaded from HuggingFace into the local cache.
- **Tokens, passwords and `.env` files.**
- **Files unrelated to the project.**

The repository will be made public when the course ends, and its entire history becomes public with it. Anything
committed once stays in the history even if it is deleted later, so check `git status` before every commit.
