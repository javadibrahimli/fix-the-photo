# Fix the Photo Before Asking the Model

Condition-aware classical preprocessing for chart and table QA on phone-captured
documents (WildDoc). Course project, Advanced Topics in Image Analysis, Fall 2026–27.
See [`docs/PROPOSAL.pdf`](docs/PROPOSAL.pdf). Licence: GPL-3.0 (the scoring code is derived from the GPL-3.0 WildDoc repo).

The VLM (Qwen2.5-VL-7B-Instruct) is frozen; only the image given to it changes.

## Layout

```
bbl/                    the package
  data.py               WildDoc index, fixed subsets, photo + clean-image extraction
  prompts.py            VLMEvalKit WildDoc prompts (verbatim)
  vlm.py                Qwen2.5-VL-7B wrapper (VLMEvalKit settings, greedy)
  scoring.py            official WildDoc metrics + per-row correctness
  wilddoc_utils.py      vendored from bytedance/WildDoc (GPL-3.0)
  preprocess/           corrections: fn(img RGB uint8, info) -> img, registered by name
configs/
  subset_main.json      the fixed 2,000-photo evaluation subset
  night_queue.txt       runs for scripts/run_queue.py
scripts/
  make_subset.py        build subset CSV, extract its photos and clean images
  run_eval.py           run the VLM with a preprocessing pipeline, then score (resumable)
  run_queue.py          run a queue of evaluations, stop at a given time (overnight)
  compare.py            delta + bootstrap CI, gap recovery, harm rate, McNemar
tests/                  CPU-only tests (scoring vs. the official 72B output), run in CI
data/subsets/main.csv   which WildDoc rows are in the subset (images are NOT in the repo)
results/<subset>/<run>/ config.json (incl. git commit), predictions.jsonl, scored.csv, summary.csv
docs/                   proposal, later report and slides
third_party/wilddoc_official/  git submodule: official WildDoc repo (metric code, 72B output)
```

See [CONTRIBUTING.md](CONTRIBUTING.md) for the branch / PR / experiment workflow.

## Setup

```bash
git clone --recurse-submodules <repo-url> && cd BBL-588
pip install -r requirements-dev.txt
python -m pytest -q                      # scoring sanity check, CPU only
python -c "from huggingface_hub import snapshot_download as d; d('ByteDance/WildDoc', repo_type='dataset', local_dir='data/wilddoc')"
python -c "from huggingface_hub import snapshot_download as d; d('HuggingFaceM4/ChartQA', repo_type='dataset', local_dir='data/clean/chartqa', allow_patterns=['data/test-*']); d('terryoo/TableVQA-Bench', repo_type='dataset', local_dir='data/clean/tablevqa')"
python scripts/make_subset.py configs/subset_main.json
```

## Running

```bash
python scripts/run_eval.py --subset main --pipeline raw                  # photos, no correction
python scripts/run_eval.py --subset main --pipeline raw --source clean   # clean upper bound
python scripts/run_eval.py --subset main --pipeline identity             # must equal raw
python scripts/run_eval.py --subset main --pipeline rotate+rectify       # once modules exist
python scripts/compare.py --subset main --runs identity rotate+rectify   # delta, CI, gap recovery, harm, McNemar
```

## Baseline (subset `main`, Qwen2.5-VL-7B, max_pixels 3.2 MP)

| | ours | paper (7B) |
|---|---|---|
| ChartQA clean | 88.3 | 87.6 |
| TableVQA clean | 77.5 | 75.9 |
| ChartQA WildDoc | 56.1 | 64.8 |
| TableVQA WildDoc | 55.5 | 57.2 |

`identity` reproduces `raw` exactly (2000/2000 identical answers).
The ChartQA gap: our subset is ~3 points harder (released 72B output: 63.5 on it vs
66.3 overall), and on photos the 7B model appends `%` to 17.8% of its ChartQA answers
(3.3% on clean images), which the official metric reads as /100. Ignoring a trailing
`%` gives 67.1.

## Adding a correction

```python
# bbl/preprocess/illum.py   (import it in bbl/preprocess/__init__.py)
from . import register

@register("illum_div")
def illum_div(img, info):
    ...                      # return img unchanged if not applicable,
    info["applied"] = True   # and record what happened in info (logged per image)
    return out
```

## Notes on faithfulness to the official evaluation

- **Scoring** follows `bytedance/WildDoc/calculate_metric.py`. One deliberate
  difference: DocVQA answers are stored as `"['a', 'A']"`; the official repo never
  unpacks them (DocVQA ≈ 24 for the released 72B output), VLMEvalKit does (≈ 81).
  We follow VLMEvalKit. On the released Qwen2.5-VL-72B output our scorer gives
  ChartQA 66.29 / TableVQA 64.87 vs. 66.5 / 64.8 in the paper.
- **Clean images** are matched by qid: ChartQA qid = row of the HF ChartQA test
  parquet; TableVQA qid = row of the TableVQA-Bench subset parquet + offset
  (fintabnetqa 0, vtabfact 250, vwtq_syn 500, vwtq 750). Question and answer text
  match for 100% of rows.
- **Image budget (deviation):** VLMEvalKit uses `max_pixels = 16384·28²` (12.8 MP).
  On our 24 GB RTX 4090 without flash-attention, photos above ~4 MP spill into
  shared memory (9.4 MP: 409 s, 52 GB peak). We use `4096·28²` (3.2 MP; worst
  case 2.2 s / 20.1 GB), which downscales 9.2% of the subset's photos. Every
  run records its `max_pixels` in `config.json`.
- **Subset** (`configs/subset_main.json`): 500 whole question groups × 4 captures
  = 2,000 photos, seed 0. TableVQA subsets are equal-sized since the official
  metric macro-averages them.
