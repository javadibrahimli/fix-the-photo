# Working with the preprocessing branch

The contribution branch is `feature/document-preprocessing`. It contains the standalone grading file,
RGB evaluation adapters, tests, English documentation and compact illustrated examples.

## 1. Check out the prepared contribution

For a new checkout:

```bash
git clone --recurse-submodules git@github.com:javadibrahimli/fix-the-photo.git
cd fix-the-photo
git switch --track origin/feature/document-preprocessing
```

If you already have this checkout:

```bash
cd fix-the-photo
git switch feature/document-preprocessing
git pull --ff-only
```

## 2. Install the CPU dependencies and run the checks

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-preprocess.txt pytest pandas scipy openpyxl pyarrow
python -m pytest -q
```

## 3. Regenerate the documented examples

```bash
python src/document_preprocessing.py --demo \
  --output results/preprocessing_preview/demo \
  --assets docs/assets/preprocessing
```

The command generates the synthetic input, independent filter examples, two credited real-photo
illustrations and a final scan-style comparison. All captions are English. Review
[`preprocessing.md`](preprocessing.md) and the updated JPEGs before committing.

To process your local 100-photo selection:

```bash
python src/document_preprocessing.py --input data/preprocessing_samples \
  --output results/preprocessing_preview/local_100
```

## 4. Add a code update

```bash
git status --short
git diff
git add src/document_preprocessing.py bbl/preprocess/document_scan.py \
  bbl/preprocess/__init__.py tests/test_document_preprocessing.py \
  requirements-preprocess.txt pyproject.toml .github/workflows/tests.yml .gitignore
python -m pytest -q
git diff --cached --stat
git commit -m "Improve document preprocessing"
```

## 5. Add the associated illustrations and documentation

```bash
git add README.md docs/preprocessing.md docs/GIT_WORKFLOW.md \
  docs/preprocessing_samples.csv docs/assets/preprocessing
git diff --cached --stat
git commit -m "Update illustrated preprocessing examples"
git push -u origin feature/document-preprocessing
```

The full-resolution WildDoc selection and bulk generated outputs are ignored. The committed photo
examples are the downscaled documentation illustrations permitted by `CONTRIBUTING.md`, with credits
in the walkthrough and asset manifest. Do not force-add the dataset or generated preview folders.

## 6. Request review

Open a pull request from `feature/document-preprocessing` to `main` on GitHub and use the repository's
PR template. Describe the preprocessing change and the tests. Leave Qwen experiment results empty
until the fixed-subset GPU runs and matched crop-only comparison have actually been performed.
The repository requires passing checks and the other team member's approval before merging.
