# Working on this repo

## Branches and pull requests

- `main` always runs. Never commit to it directly.
- One branch per piece of work: `feature/rectify`, `feature/illum`, `exp/crop-vs-rectify`, `fix/percent-score`.
- Open a pull request; the other team member reviews and merges. Keep PRs small (one module or one experiment).
- `python -m pytest` must pass before merging (CI runs it automatically).

## Who owns what

Each correction lives in its own file under `bbl/preprocess/`, so two people rarely touch the same file.
Track work as GitHub issues (one issue per module / experiment) and assign them.

## Adding a correction

1. `bbl/preprocess/<name>.py`, registered with `@register("<name>")`, signature `fn(img, info) -> img`
   (RGB uint8 in and out). If it cannot act safely, return the input unchanged and say why in `info`.
2. Import it in `bbl/preprocess/__init__.py`.
3. Add a test in `tests/` (e.g. a synthetic image with known corners).

## Running and committing experiments

1. Add a line to `configs/night_queue.txt` (or run `scripts/run_eval.py` directly).
2. Commit the code **before** running: `config.json` records the git commit and whether the tree was dirty.
   Results from a dirty tree are fine for exploration but should not go in the report.
3. Commit the run folder `results/<subset>/<run>/` (`config.json`, `predictions.jsonl`, `scored.csv`, `summary.csv`).
   They are small, and committing them avoids re-running the same experiment on the other machine.
4. Compare with `scripts/compare.py` and paste the table into the PR.

## Never commit

WildDoc images or parquet files (academic-use licence, no redistribution), model weights, tokens / `.env`.
The repo will become public at the end of the project and its whole history goes with it.
