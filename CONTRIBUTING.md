# Contributing

This project is developed by a team of two. All work happens on branches and reaches `main` only through a
reviewed pull request whose tests pass. This document describes that workflow, and the rules for adding
corrections, running experiments and committing results.

## Contents

- [The workflow at a glance](#the-workflow-at-a-glance)
- [Rules for `main`](#rules-for-main)
- [Step by step](#step-by-step)
- [Branches](#branches)
- [Commits](#commits)
- [Pull requests](#pull-requests)
- [Review](#review)
- [Keeping a branch up to date](#keeping-a-branch-up-to-date)
- [Setup](#setup)
- [Adding a correction](#adding-a-correction)
- [Running experiments](#running-experiments)
- [Committing results](#committing-results)
- [Tests](#tests)
- [What must never be committed](#what-must-never-be-committed)
- [Repository settings](#repository-settings)

## The workflow at a glance

```mermaid
gitGraph
    commit id: "main"
    branch feature/rectify
    checkout feature/rectify
    commit id: "page detection"
    commit id: "perspective warp"
    checkout main
    branch exp/crop-vs-rectify
    checkout exp/crop-vs-rectify
    commit id: "crop-only control"
    checkout main
    merge feature/rectify id: "PR #1: tests pass, reviewed"
    checkout exp/crop-vs-rectify
    merge main id: "update from main"
    commit id: "results"
    checkout main
    merge exp/crop-vs-rectify id: "PR #2: tests pass, reviewed"
```

1. Create a branch from the latest `main`.
2. Commit your work on that branch and push it.
3. Open a pull request.
4. The tests run automatically. The other team member reviews.
5. When the tests pass and the review is approved, the pull request is merged into `main` and the branch is deleted.

## Rules for `main`

| Rule | Why |
|:---|:---|
| Nobody pushes to `main` directly, including the repository owner. | `main` is what both of us build on. It must always work. |
| Every change goes through a pull request. | The other person sees every change before it lands. |
| A pull request is merged only when the tests pass. | A broken scorer or pipeline would silently invalidate every later result. |
| A pull request is merged only after the other team member approves it. | Two people, two pairs of eyes. The author never approves their own work. |
| Pull requests are merged with **squash and merge**. | One pull request becomes one commit on `main`, which keeps the history readable. |
| Merged branches are deleted. | Only active work is visible as a branch. |

These rules are enforced by GitHub, see [Repository settings](#repository-settings).

## Step by step

**1. Start from an up-to-date `main`.**

```bash
git switch main
git pull
git switch -c feature/rectify
```

**2. Work and commit on your branch.** Commit often; small commits are easier to review.

```bash
git add bbl/preprocess/rectify.py tests/test_rectify.py
git commit -m "Add edge-based page detection"
```

**3. Run the tests locally before pushing.**

```bash
python -m pytest -q
```

**4. Push the branch and open a pull request.**

```bash
git push -u origin feature/rectify
gh pr create --fill
```

Open the pull request early, as a draft (`gh pr create --draft`), if you want feedback before the work is
finished.

**5. Wait for the checks and the review.** Address review comments with new commits on the same branch; push them
and the pull request updates itself.

**6. Merge.** Once the checks are green and the review is approved, use **Squash and merge** on GitHub, then delete
the branch. Locally:

```bash
git switch main
git pull
git branch -d feature/rectify
```

## Branches

One branch per piece of work, named with a prefix:

| Prefix | Use | Example |
|:---|:---|:---|
| `feature/` | new code, such as a correction or a tool | `feature/rectify` |
| `exp/` | an experiment and its results | `exp/crop-vs-rectify` |
| `fix/` | a bug fix | `fix/percent-score` |
| `docs/` | README, report, slides | `docs/report-draft` |

Keep branches short-lived: days, not weeks. Two people working on long-lived branches will spend their time
resolving conflicts. Each correction lives in its own file under `bbl/preprocess/`, so two branches rarely touch
the same file.

## Commits

- One logical change per commit. Keep code and result files in separate commits.
- The subject line is in English, in the imperative mood, at most 72 characters:
  `Add colour-based page segmentation fallback`, not `fixed stuff` or `update`.
- Use the body to explain *why*, when it is not obvious from the change.

## Pull requests

- **One topic per pull request**: one correction, one experiment or one fix. A pull request that does three
  things is reviewed badly or not at all.
- **Fill in the template.** Say what the change does and, for experiments, paste the output of
  `scripts/compare.py` together with the commit the runs were made with.
- **Link the issue** it resolves (`Closes #12`). Work is planned as GitHub issues, one per correction or
  experiment, each assigned to one person.
- **Keep it reviewable.** Aim for a pull request the other person can review in under half an hour.

## Review

The reviewer is the other team member. A review is a check, not a formality. The reviewer confirms that:

- [ ] the tests pass (the check on the pull request is green),
- [ ] the change does what the pull request says, and nothing else,
- [ ] a new correction leaves the image unchanged when it cannot act safely and logs why,
- [ ] reported numbers come from committed code (`"git_dirty": false` in the run's `config.json`),
- [ ] result folders are complete, and no data, images or secrets are included.

Then the reviewer either **approves**, or **requests changes** with concrete comments. Questions and
suggestions that should not block the merge are marked as such.

Try to review within a day. If a review is blocking you, start the next piece of work on a new branch from `main`
rather than stacking it on the unmerged one.

## Keeping a branch up to date

When `main` has moved on while you were working, bring your branch up to date before merging:

```bash
git switch feature/rectify
git fetch origin
git merge origin/main        # resolve any conflicts, then commit
python -m pytest -q
git push
```

Never force-push to a branch the other person is also working on.

## Setup

```bash
git clone --recurse-submodules https://github.com/javadibrahimli/fix-the-photo.git
cd fix-the-photo
pip install -r requirements-dev.txt
python -m pytest -q
```

If you cloned without `--recurse-submodules`, run `git submodule update --init` once. The scoring code and the
tests run on CPU; running the model needs an NVIDIA GPU with 24 GB of memory.

Download the data (about 9 GB) and build the evaluation subset. Data, images and model weights stay on each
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

## Adding a correction

A correction is a function from an RGB `uint8` image to an RGB `uint8` image. The algorithm lives in its own
module under `bbl/preprocess/`, and a thin wrapper registers it by name in
[`bbl/preprocess/pipelines.py`](bbl/preprocess/pipelines.py):

```python
# bbl/preprocess/glare.py
def remove_glare(img: np.ndarray, info: dict) -> np.ndarray:
    mask = find_glare(img)
    if mask is None:
        info["skipped"] = "no glare found"
        return img
    info["glare_fraction"] = round(float(mask.mean()), 4)
    return fill_glare(img, mask)


# bbl/preprocess/pipelines.py
@register("glare")
def glare(image: np.ndarray, info: dict) -> np.ndarray:
    from .glare import remove_glare

    return remove_glare(image, info)
```

Corrections are chained with `+` on the command line, for example `--pipeline rectify+orient`. A step can read
what earlier steps recorded through `info["_earlier"]`; `orient` uses it to know whether `rectify` found a page.
The existing corrections are described in [docs/preprocessing.md](docs/preprocessing.md).

1. **When in doubt, do nothing.** If the correction cannot act reliably, it returns the input unchanged and writes
   the reason into `info`. A wrong correction is worse than none.
2. **Record what happened.** Everything written into `info` is stored per photo in `predictions.jsonl`; later
   analysis is built on it.
3. **Be deterministic.** The same input must always give the same output.
4. **Test it.** Add a test in `tests/`, for example a synthetic page with known corners that must be recovered.
5. **Keep `info` small.** It is written for every photo; a few hundred bytes, not full reports.
6. **Tune on development data only.** In phase 2 the development data are the 400 photos of `--subset dev` and the
   2,000 photos of `--subset main`, plus external labelled data. Every change is checked on both and must not make
   `dev` worse. Never look at any other photo of the full benchmark: the final result comes from the photos whose
   questions were never used in development.
7. **Keep neural components optional.** The main system is classical. A neural step may only act where a classical
   step gives up, under its own correction name (like `rectify_ai` and `orient_ai`), and is reported next to the
   classical result.

## Running experiments

1. **Merge the code first, then run.** Numbers that go into the report must come from code that is on `main`.
   Each run records the git commit and whether the working tree had uncommitted changes in `config.json`.
   Exploratory runs on a branch are fine, but rerun them from `main` before reporting them.
2. **Use the fixed subsets.** Ideas are tuned on `--subset dev` and checked on `--subset main`, which is never used
   for tuning. The final system is run once on `--subset full`, the complete WildDoc ChartQA and TableVQA test data.
   Within a subset every run uses the same photos, so comparisons are paired.
3. **Run**, either directly or overnight through the queue:

   ```bash
   python scripts/run_eval.py --subset main --pipeline rectify
   python scripts/run_queue.py configs/night_queue.txt --stop-at 07:30
   ```

   Runs are resumable; stopping one loses nothing.
4. **Share the GPU considerately.** A run occupies up to 20 GB of GPU memory for one to two hours. Prefer the
   overnight queue for full runs and use `--limit` for quick checks during the day.
5. **Compare** against the baseline and the controls, and always report a correction together with its crop-only
   control:

   ```bash
   python scripts/compare.py --subset main --runs crop rectify
   ```

## Committing results

Results are committed on an `exp/` branch and merged through a pull request like code. Commit the complete run
folder `results/<subset>/<run>/`:

| File | Content |
|:---|:---|
| `config.json` | arguments, model, `max_pixels`, git commit |
| `predictions.jsonl` | model answer, run time and correction log for every photo |
| `scored.csv` | per-photo correctness |
| `summary.csv` | accuracy and consistency per benchmark |

These files are small. Committing them means nobody has to repeat a run to look at its results, and every number
in the report can be traced back to the run that produced it. Never edit result files by hand; if a run was wrong,
fix the code and run it again.

## Tests

- `python -m pytest -q` runs on the CPU. It needs neither the GPU, the model nor the downloaded
  dataset; the scoring test uses the official WildDoc 72B output from the submodule.
- The same tests run automatically on every push and every pull request
  ([`.github/workflows/tests.yml`](.github/workflows/tests.yml)). A pull request with a failing check cannot be
  merged.
- Every new correction comes with a test.
- `bbl/scoring.py` and `bbl/wilddoc_utils.py` are not changed without a test showing that the official scores are
  still reproduced.

Code style: Python 3.10 or newer, PEP 8, type hints on public functions, and the style of the surrounding code.
Name functions and constants after the algorithm they implement so that the code reads on its own; comments are
short, one line where the code is not obvious, and there are no docstrings. Learned parameters are stored as
NumPy arrays in the repository together with the script that trains them.

## What must never be committed

- **WildDoc images or parquet files, or the clean source images.** WildDoc is licensed for academic use only and
  may not be redistributed. The `.gitignore` covers the `data/` folders; do not force-add them. The only
  exception is a handful of downscaled example images in `docs/assets/` that illustrate the README, each credited
  to WildDoc and the original chart source.
- **Model weights.** They are downloaded from HuggingFace into the local cache.
- **Tokens, passwords and `.env` files.**
- **Files unrelated to the project.**

The repository will become public when the course ends, and its entire history becomes public with it. Anything
committed once stays in the history even if it is deleted later, so check `git status` before every commit.

## Repository settings

The rules for `main` are enforced with a branch protection rule (or ruleset) on `main` in
**Settings > Branches**:

| Setting | Value |
|:---|:---|
| Require a pull request before merging | on |
| Required approvals | 1 |
| Dismiss stale approvals when new commits are pushed | on |
| Require status checks to pass before merging | on, check: `test` |
| Require branches to be up to date before merging | on |
| Do not allow bypassing the above settings | on |
| Allow force pushes / deletions | off |

In **Settings > General > Pull Requests**, allow only **squash merging** and enable **Automatically delete head
branches**.

These settings are active on the repository.
