# Test 07: ChartQA-test_human-1-12

Photo: WildDoc (ByteDance, academic use). Original chart: Pew Research Center, via ChartQA.

Perspective: **applied**. Clockwise reading rotation: **0 degrees**. Reading-direction evidence: **accepted**.

![Original phone-photo preview](../../inputs/ChartQA-test_human-1-12.jpg)

## Input and final color result

![Input and final color result](comparison.jpg)

## Each preprocessing step

Every pair shows the actual input and output of that stage. Skipped corrections are identified explicitly; a configured size limit may still resize an unverified input. No filter is forced for illustration.

### Input and EXIF orientation — skipped / no change needed

EXIF orientation: 1. Subsequent corner coordinates refer to the oriented raster.

![Input and EXIF orientation: before and after](steps/00_input_exif.jpg)

### Document corners and boundary verification — annotation only

Green: accepted corners. Orange: unverified proposal; no perspective warp. Annotations are never passed to the next operation.

![Document corners and boundary verification: before and after](steps/01_corners.jpg)

### Perspective rectification from the four corners — applied

The four page corners map to the output rectangle; the warp corrects planar perspective and removes the surrounding background.

![Perspective rectification from the four corners: before and after](steps/02_perspective.jpg)

### Rotation into reading orientation — skipped / no change needed

Clockwise rotation: 0 degrees. Method: tesseract_four_rotation_readability. Reading-direction evidence accepted.

![Rotation into reading orientation: before and after](steps/03_orientation.jpg)

### Residual text-line deskew — applied

Text projection and Hough lines checked after perspective correction. Applied deskew: -5.45 degrees.

![Residual text-line deskew: before and after](steps/04_deskew.jpg)

### Remove surroundings outside paper — applied

Pixels outside the detected paper silhouette are set to white; printed content inside the page is retained.

![Remove surroundings outside paper: before and after](steps/05_background.jpg)

### Curved boundary flattening — skipped / no change needed

Boundary-guided Coons patch with bounded displacement and positive Jacobian. Internal creases may remain; no detail is synthesized.

![Curved boundary flattening: before and after](steps/06_dewarp.jpg)

### Edge-preserving denoising — skipped / no change needed

Estimated noise sigma=0.00; threshold=2.00. Bilateral filtering is applied only when sufficient noise is detected.

![Edge-preserving denoising: before and after](steps/07_denoise.jpg)

### Shadow and illumination correction — applied

Global automatic exposure only: gamma=0.9500. The same mild pointwise lookup table is used everywhere and for every color channel. Texture, chart structure and visible shadows are retained; no local shadow removal or background reconstruction.

![Shadow and illumination correction: before and after](steps/08_illumination.jpg)

### Brightness or local contrast adjustment — skipped / no change needed

No additional gamma, CLAHE or local contrast adjustment is applied after the automatic exposure assessment.

![Brightness or local contrast adjustment: before and after](steps/09_tone.jpg)

### Conservative sharpening — skipped / no change needed

Laplacian variance=170.4. Thresholded unsharp is used only for moderate blur and low noise.

![Conservative sharpening: before and after](steps/10_sharpen.jpg)

### Text branch: grayscale conversion — applied

A separate grayscale text branch is created. The color document remains available in final_color.png.

![Text branch: grayscale conversion: before and after](steps/11_grayscale.jpg)

### Text branch: Sauvola binarization — applied

Local mean/std Sauvola: window=33, k=0.20, R=128. Use the color output for charts with colored fills.

![Text branch: Sauvola binarization: before and after](steps/12_sauvola.jpg)

## Complete workflow

![All processing steps](all_steps.jpg)

## Final scan-style outputs

![Final color scan](final_color.jpg)

[Binary text output](final_binary.png) · [Execution record](report.json)

The color result retains chart fills. The binary output is a separate text branch. A single homography does not flatten folds; these outputs are not Adobe Scan results.
