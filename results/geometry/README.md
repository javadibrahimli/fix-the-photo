# Document geometry evaluation

The comparison starts at `origin/feature/page-detection` commit `5bc1ef1`. Both runs use the same JPEGs, CPU processing and frozen orientation weights. For local OCR install Tesseract with `eng` and `osd`. No remote service receives the photos.

## Results

For highest measured orientation accuracy use `apply_pipeline(rgb, "rectify+orient_ai")` with Tesseract installed. The default classical path remains available as `rectify+orient`. See [per-case gains, regressions and remaining failures](summary.txt) and the paired CSV files in this directory.

| Measure | Before | Final |
| --- | ---: | ---: |
| Dev upright, classical | 286/296 (96.62%) | 289/296 (97.64%) |
| Dev upright, OCR backup | 291/296 (98.31%) | 293/296 (98.99%) |
| Dev originally upright turned incorrectly, OCR backup | 3/133 | 0/133 |
| Dev rotated inputs corrected, OCR backup | 161/163 | 160/163 |
| Dev unique registered JPEGs upright, OCR backup | 242/246 | 243/246 |
| Main100 upright, classical | 94/100 | 93/100 |
| Main100 upright, OCR backup | 96/100 | 99/100 |
| Main100 originally upright turned incorrectly, OCR backup | 1/49 | 0/49 |
| Main100 rotated inputs corrected, OCR backup | 48/51 | 50/51 |
| Synthetic development, all four corners within 1% of diagonal | 89/100 | 95/100 |
| Synthetic validation, all four corners within 1% of diagonal | 91/100 | 94/100 |

The OCR path corrected three previous errors and introduced one on dev. Tesseract chose 270° on `TableVQA-vtabfact-1-498` where the new classical step correctly chose 180°. On Main100 the OCR path gained three with no losses. Sample sizes and repeated content limit generalization. Raw angle agreement for OCR was 288 → 290 of 296 and 95 → 98 of 100. The classical path lost one net case on Main100.

Physical localization improved on the synthetic scenes. On real dev photos, detections stayed at 375/400, accepted registered pages at 281/296, and at least 98% content coverage at 218/296. Content IoU ≥ 0.90 fell from 99 to 98 of 296. Median content corner error among detections moved from 3.65% to 3.60% of the diagonal. Main100 stayed at 97 detections, 75 with at least 98% coverage and 44 with IoU ≥ 0.90. Real physical corner accuracy remains unverified.

## Method

* `rectify` samples 96 intensity profiles normal to each mask side. It fits a robust Welsch line to signed transitions and checks support in each quarter of the edge. The native-resolution adjustment requires three supported sides, small vertex displacement and a convex result in bounds. On missing boundaries or suspected desk masks, morphological closing suppresses print before a weaker Canny search. Replacement requires four verified sides. An existing mask must also substantially enclose the replacement.
* `orient` uses a second scale and a 90° analysis rotation when the native score is below 0.75 with at least 20 character votes. It maps the second distribution back to the original coordinate system before averaging. It leaves the input unchanged below 0.60 or with fewer than ten votes. The confidence values are classifier scores, with no independent probability calibration.
* `orient_ai` also asks local Tesseract for a decision when the classical result is unresolved or its score is below 0.90. If neither OSD nor four-way readability passes the existing checks, the classical decision stands. The OCR path can be slower and depends on available language files and subprocess timeouts.

The design draws on [Tropin et al., Approach for Document Detection by Contours and Contrasts](https://arxiv.org/abs/2008.02615) and the component voting approach of [Combined Orientation and Script Detection using the Tesseract OCR Engine](https://research.google/pubs/combined-orientation-and-script-detection-using-the-tesseract-ocr-engine/). The thresholds and second-view fusion here are project-specific. These experiments do not establish a universal ranking of methods.

## Evaluation protocol

* Dev uses all 400 entries (332 distinct JPEG hashes). Only 296 have valid digital registration. The repository's existing fusion weights were fitted on these 296. Treat this as development evidence. Each JPEG hash is counted once in the deduplicated orientation summary.
* Main100 takes the first registered capture of each group in SHA-256 order of the capture ID, stopping after 50 ChartQA and 50 TableVQA groups. None of these groups appears in dev. The 2,000-photo source split has previously been used for detector development in the repository. This sample cannot establish performance across all 2,000.
* A quarter turn is correct if it makes the registered content top edge point right within 45°. We transform the edge through the same rectification geometry first, using corners logged to 0.1 pixel. This accounts for a homography that already changed the quadrant. Raw label agreement is reported separately. The test measures orientation, not OCR text or downstream question-answer accuracy.
* WildDoc registration marks the digital content, which can lie well inside the sheet. IoU and coverage on this set measure content framing. No manual physical corner labels are available for these photos. Misses count against the full registered denominator. The corner error median is conditional on detection.
* The synthetic generator projects a fixed page onto dark, midtone, textured and framed backgrounds, varying perspective, illumination, blur and noise. Ground truth is the four projected source vertices. The maximum of the four cyclically matched distances is divided by the image diagonal. The first seed (813) informed development. Seed 20417 was run after the algorithm was fixed. Neither simulates all real folds, cropping or glare.

## Reproduction

The second-view cutoff was lowered from 0.90 to 0.75 during development after reviewing initial results. All potentially affected classical predictions were recomputed, keeping the original OCR evidence for identical rectifications where the OCR gate stayed open. Main100 was inspected during iteration and should be treated as a secondary check.

The dev and first synthetic comparisons used OpenCV 4.11.0. The main sample, second synthetic run and full unit suite used the repository pin 5.0.0.93. Both environments used Python 3.11, NumPy 1.26.4 and Tesseract 5.5.1. Compare versions within each set. To obtain the baseline, copy the two measurement scripts into a clean checkout of 5bc1ef1 and use the corresponding `-before.csv` filenames. Use absolute image paths if the checkout is outside this workspace. A partial run of the same code and environment can continue with `--resume`.

```sh
python3 scripts/measure_geometry.py dev ../WildDoc_images_400 results/geometry/dev-final.csv --with-ocr --workers 3
python3 scripts/measure_boundaries.py > results/geometry/boundaries-final.csv
# Switch to the pinned environment for the following runs.
python3 scripts/measure_geometry.py main ../WildDoc_images_2000 results/geometry/main100-final.csv --sample100 --with-ocr --workers 3
python3 scripts/measure_boundaries.py --seed 20417 > results/geometry/validation-final.csv
python3 scripts/summarize_geometry.py
python3 -m pytest -q
```
