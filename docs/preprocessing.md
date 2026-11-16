# Document preprocessing on ten real phone photos

The visual test set consists of these **10 original phone captures** supplied in
`WildDoc-Datasets/WildDoc_preview`:

`ChartQA-test_human-1-{0,2,4,6,8,10,12,14,16,18}.jpg`.

**[Open the ten-photo gallery](assets/preprocessing/README.md).** Each case shows its original input
preview, actual before/after result at every stage, complete workflow panel, final color scan,
binary text output and JSON execution record. No synthetic pictures are shown in this gallery.

## Reproduce the results

From the repository root:

```bash
python -m pip install -r requirements-preprocess.txt
python src/document_preprocessing.py --demo \
  --input ../WildDoc-Datasets/WildDoc_preview \
  --output results/preprocessing_preview/preview_10 \
  --assets docs/assets/preprocessing --orientation auto
```

The exact ten filenames are validated before processing. The originals are processed at their
available resolution, with a 2200-pixel processing limit. Full intermediate PNGs remain locally in
`results/preprocessing_preview/preview_10/`. Git contains downscaled documentation inputs and results,
with source hashes and original processing dimensions in the
[test-set manifest](assets/preprocessing/manifest.json) and [CSV](assets/preprocessing/test_set.csv).
Each input preview keeps its original filename.

To try the bundled, downscaled inputs without the original dataset:

```bash
python src/document_preprocessing.py --input docs/assets/preprocessing/inputs \
  --output results/preprocessing_preview/bundled_10 --limit 10 --orientation auto
```

Those bundled inputs have already been downscaled, so a rerun is a preview demonstration rather than
an exact full-resolution reproduction. No manual rotation hints are used for the documented ten-photo run.

## Processing stages

The complete implementation is [`src/document_preprocessing.py`](../src/document_preprocessing.py).
Algorithms are separate functions in that file. Follow any gallery case to see each stage on that
same real photograph; filters are not forced simply to make a visible difference.

| Stage | Algorithm and decision |
|---|---|
| Input | Apply EXIF orientation and decode an 8-bit color raster. |
| Corners | Multi-threshold Canny and low-saturation paper segmentation; check silhouette contrast, area and corner geometry. Curved silhouettes use hull proposals; straight edge proposals use Welsch refinement. A bounded 500-pixel, three-iteration color graph-cut refines the silhouette to retain shadowed paper. |
| Perspective | Map supported corners to a rectangle with a homography; otherwise preserve the unverified page. |
| Reading direction | Optional installed Tesseract OSD and four-rotation readability comparison; accept sufficient evidence or retain uncertainty. |
| Deskew | Character-component projection energy with Hough verification; reject conflicting estimates. |
| Background removal | Mask pixels outside the detected paper silhouette to white after perspective and orientation. |
| Curved boundary | Fit four anchored cubic boundary offsets and use a Coons patch inverse remap. Require bounded displacement, consistent fits, source bounds and a positive sampled Jacobian. |
| Denoising | Estimate weak-gradient noise and apply bilateral filtering only when warranted. |
| Illumination | Estimate exposure from bright, low-saturation paper pixels. Apply one global gamma lookup table, limited to 0.95–1.00, equally to every pixel and color channel; skip adequately exposed images. No spatial filtering, local gain or shadow reconstruction. |
| Tone | Additional tone adjustment is disabled: no second gamma, CLAHE or local contrast operation. |
| Sharpening | Apply one mild, thresholded unsharp operation only for supported blur/noise conditions. |
| Grayscale | Create a separate text branch while retaining the final color image. |
| Sauvola | Local mean/std thresholding for the separate binary text output. |

Every case records the applied/skipped state, parameters and dimensions. Planar results include a transformation matrix. Nonlinear results set that matrix to null and record the inverse planar matrix, normalized boundary coefficients and output dimensions needed to reconstruct the remap.
The corner overlay is an annotation only and is never passed into the following image operation.
The all-steps panel preserves the actual sequence of processing results.

## Classical and hybrid orientation modes

`--orientation geometry` requires only NumPy, OpenCV and Pillow. It reports ambiguous 90/270-degree
candidates without guessing the upright end. `--orientation auto`, used in the documented gallery,
checks an already installed Tesseract with `osd` and `eng` data. OSD uses a trained character classifier;
the readability fallback uses a small LSTM reader. This variant is explicitly hybrid. It does not
download models or retain recognized text. Missing dependencies or weak evidence leave the direction
unresolved; this is visible in the case record.

## Integration and validation

The RGB adapters are `scan` (classical), `scan_reading` (optional hybrid) and `scan_crop` (matched crop-only
control). Qwen receives the color result. The file CLI applies EXIF before analysis; the in-memory API
uses the decoded RGB raster supplied by the evaluation harness.

```bash
python -m pytest -q
python src/document_preprocessing.py --self-test
```

Synthetic fixtures remain useful for mathematical unit tests of known corners, rotations and threshold
formulas. They are not presented as photo examples in the repository documentation.

The ten photos are a **visual test set, not a labeled accuracy benchmark**. No Qwen accuracy gain,
real corner accuracy, calibrated direction accuracy or commercial scanner comparison is claimed.
The boundary correction approximates smooth page curvature. It cannot reconstruct arbitrary internal creases, occluded letters or the physical page aspect ratio. Global exposure adjustment retains local shadows, texture and folds rather than attempting to remove them. A skipped perspective stage means that the boundary
was not sufficiently supported; it is not a successful scan. Inspect the output and recorded reasons.

## Image provenance

Photos: **WildDoc, ByteDance, academic use**, through the ChartQA benchmark. Original chart publishers
are **Our World in Data** and **Pew Research Center**, identified separately for each case; the original
chart source labels remain visible in the previews. Source hashes identify the exact supplied files.
The original-resolution source folder is unchanged. The committed images are documentation previews.

Boundary correction follows the boundary-interpolation principle described by Tsoi and Brown in
[Geometric and Shading Correction for Images of Printed Materials (CVPR 2004)](https://www.cse.yorku.ca/~mbrown/pdf/cvpr04_tsoi.PDF).
This implementation uses a lightweight polynomial Coons approximation, rather than reproducing their full surface model.
It is not a claim of state-of-the-art performance.

Method references: [OpenCV transforms](https://docs.opencv.org/4.x/da/d54/group__imgproc__transform.html),
[robust line fitting](https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html),
[Sauvola](https://scikit-image.org/docs/stable/api/skimage.filters.html#skimage.filters.threshold_sauvola),
and [Tesseract orientation estimation](https://tesseract-ocr.github.io/docs/Combined_Orientation_and_Script_Detection_using_the_Tesseract_OCR_Engine.pdf).

## Final scan-style outputs

The gallery ends each case with its actual final color output and a link to the binary text branch.
[Browse the ten final results alongside their input photographs](assets/preprocessing/README.md).
These are outputs of this implementation in the style of a document scanner, not Adobe Scan outputs.
