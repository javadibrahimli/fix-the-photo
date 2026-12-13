from __future__ import annotations

from collections.abc import Callable
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np

from .imaging import as_rgb, quarter_turn, rotate_expand, sauvola, small
from .orientation.ocr import reading_orientation
from .geometry import boundary_dewarp, detect_page, page_summary, perspective, robust_skew
from .photometric import bilateral_denoise, diagnostics, exposure_gamma, noise_sigma, normalize_illumination, unsharp_luminance


def _pipeline_bgr(
    im: np.ndarray,
    args: SimpleNamespace,
    report: dict,
    stage: Callable,
    artifact: Callable,
) -> tuple[np.ndarray, np.ndarray]:
    source_image = im.copy()
    initial = report["input_metrics"]
    page, edges = detect_page(im)
    report["page_detection"] = page
    artifact("detection_edges.png", edges)
    overlay = im.copy()
    display = page["corners"] or (
        page["top_candidates"][0]["corners"] if page["top_candidates"] else []
    )
    if display:
        cv2.polylines(
            overlay,
            [np.rint(display).astype(np.int32)],
            True,
            (0, 190, 0) if page["found"] else (0, 130, 255),
            max(2, max(im.shape[:2]) // 400),
        )
        for i, p in enumerate(display):
            cv2.putText(
                overlay,
                str(i),
                tuple(np.rint(p).astype(int)),
                cv2.FONT_HERSHEY_SIMPLEX,
                1.0,
                (0, 0, 255),
                2,
            )
    stage(
        "corners",
        overlay,
        False,
        page["reason"],
        visualization=True,
        accepted=page["found"],
        description="Green: accepted corners. Orange: unverified proposal; no perspective warp. Annotations are never passed to the next operation.",
    )
    matrix = np.eye(3)
    if page["found"]:
        im, matrix = perspective(im, page["corners"], args.max_side or max(im.shape[:2]))
        stage(
            "perspective",
            im,
            True,
            "Supported four-point homography",
            matrix=matrix.tolist(),
            description="The four page corners map to the output rectangle; the warp corrects planar perspective and removes the surrounding background.",
        )
    else:
        report["warnings"].append(
            "PAGE_UNVERIFIED: full-frame photometric processing; no perspective correction"
        )
        im = small(im, args.max_side) if args.max_side else im
        sx, sy = (
            im.shape[1] / initial["size_wh"][0],
            im.shape[0] / initial["size_wh"][1],
        )
        matrix = np.array([[sx, 0, (sx - 1) / 2], [0, sy, (sy - 1) / 2], [0, 0, 1.0]])
        stage(
            "perspective",
            im,
            False,
            "No reliable quadrilateral; resize only if necessary",
            matrix=matrix.tolist(),
            description="Insufficient boundary evidence: perspective correction skipped. The preview may be resized only when a size limit is requested.",
        )
    if args.rotate is not None:
        orientation = dict(method="user", clockwise=args.rotate, semantic_direction_resolved=True,
                           reason="explicit_user_override")
    elif args.orientation == "ensemble":
        from .orientation.fusion import resolve_rotation

        orientation = resolve_rotation(im, page["found"], ai_fallback=True, ensemble=True)
        method = orientation.get("fallback", "classical")
        if method == "none":
            method = "classical"
        orientation.update(method=method, semantic_direction_resolved=orientation["confident"],
                           reason=method if orientation["confident"] else "uncertain_orientation")
    else:
        orientation = reading_orientation(im, args.orientation, args.osd_min_confidence)
    clockwise = orientation["clockwise"]
    if clockwise:
        im, rotation = quarter_turn(im, clockwise)
        matrix = rotation @ matrix
    report["reading_orientation"] = orientation
    resolved = orientation["semantic_direction_resolved"]
    stage(
        "orientation",
        im,
        bool(clockwise),
        orientation["reason"],
        estimate=orientation,
        description=f"Clockwise rotation: {clockwise} degrees. Method: {orientation['method']}. "
        + (
            "Reading-direction evidence accepted."
            if resolved
            else "The 180-degree ambiguity remains unresolved; visual review is required."
        ),
    )
    angle, skew = robust_skew(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    if angle and page["found"]:
        im, rotation = rotate_expand(im, angle)
        matrix = rotation @ matrix
    stage(
        "deskew",
        im,
        bool(angle and page["found"]),
        "Text projection plus Hough after perspective; verified page required",
        angle=float(angle) if page["found"] else 0.0,
        estimate=skew,
        description=f"Text projection and Hough lines checked after perspective correction. Applied deskew: {angle if page['found'] else 0:.2f} degrees.",
    )
    report["input_to_output_matrix"] = matrix.tolist()
    if not resolved:
        report["warnings"].append(
            "Semantic reading direction unresolved; review required or supply --rotate."
        )
    # Geometry is complete. Keep a page-support mask for photometry after rotation.
    source_mask = np.zeros((initial["size_wh"][1], initial["size_wh"][0]), np.uint8)
    if page["found"]:
        cv2.fillPoly(source_mask, [np.rint(page["silhouette"]).astype(np.int32)], 255)
    else:
        source_mask[:] = 255
    valid = (
        cv2.warpPerspective(
            source_mask, matrix, (im.shape[1], im.shape[0]), flags=cv2.INTER_NEAREST
        )
        > 0
    )
    if page["found"]:
        im[~valid] = 255
    stage(
        "background",
        im,
        page["found"],
        "Silhouette mask removes non-document pixels",
        description="Pixels outside the detected paper silhouette are set to white; printed content inside the page is retained.",
    )
    dewarp = dict(applied=False, reason="page_unverified")
    if page["found"]:
        im, dewarp, dewarp_valid = boundary_dewarp(source_image, im, matrix, page["silhouette"])
        if dewarp["applied"]:
            valid = dewarp_valid
            report["planar_input_to_output_matrix"] = matrix.tolist()
            report["input_to_output_matrix"] = None
    report["boundary_dewarp"] = dewarp
    stage(
        "dewarp",
        im,
        dewarp["applied"],
        dewarp["reason"],
        estimate=dewarp,
        description="Boundary-guided Coons patch with bounded displacement and positive Jacobian. Internal creases may remain; no detail is synthesized.",
    )
    sigma = noise_sigma(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    denoise = page["found"] and sigma > 2.0
    if denoise:
        im = bilateral_denoise(im, valid, sigma)
    stage(
        "denoise",
        im,
        denoise,
        "Weak-gradient high-pass noise estimate; bilateral edge preservation",
        sigma=sigma,
        threshold=2.0,
        description=f"Estimated noise sigma={sigma:.2f}; threshold=2.00. Bilateral filtering is applied only when sufficient noise is detected.",
    )
    gamma, exposure = (
        exposure_gamma(im, valid) if page["found"] else (1.0, dict(reason="page_unverified"))
    )
    illumination = gamma < 1.0
    im = normalize_illumination(im, valid, gamma)
    stage(
        "illumination",
        im,
        illumination,
        exposure["reason"],
        gamma=gamma,
        gamma_bounds=[0.95, 1.0],
        estimate=exposure,
        spatial_processing=False,
        description=f"Global automatic exposure only: gamma={gamma:.4f}. The same mild pointwise lookup table is used everywhere and for every color channel. Texture, chart structure and visible shadows are retained; no local shadow removal or background reconstruction.",
    )
    stage(
        "tone",
        im,
        False,
        "Additional tone adjustment disabled to preserve chart detail",
        gamma=1.0,
        clahe=False,
        description="No additional gamma, CLAHE or local contrast adjustment is applied after the automatic exposure assessment.",
    )
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    # Conservative unsharp, masked by intensity difference; never claim deconvolution.
    blur_metric = float(cv2.Laplacian(small(gray, 1000), cv2.CV_32F).var())
    sharpen = page["found"] and 20 < blur_metric < 150 and sigma < 3
    if sharpen:
        im = unsharp_luminance(im, valid)
    stage(
        "sharpen",
        im,
        sharpen,
        "Mild thresholded unsharp only for moderate blur and low noise",
        amount=0.35,
        laplacian_variance=blur_metric,
        description=f"Laplacian variance={blur_metric:.1f}. Thresholded unsharp is used only for moderate blur and low noise.",
    )
    artifact("final_color.png", im)
    gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    stage(
        "grayscale",
        gray,
        True,
        "Separate text branch; color output retained",
        description="A separate grayscale text branch is created. The color document remains available in final_color.png.",
    )
    binary, window = sauvola(gray, max(25, (min(gray.shape) // 30) | 1))
    binary[~valid] = 255
    stage(
        "sauvola",
        binary,
        True,
        "Adaptive local mean/std threshold; color graphics retained in final_color",
        window=window,
        k=0.2,
        R=128,
        description=f"Local mean/std Sauvola: window={window}, k=0.20, R=128. Use the color output for charts with colored fills.",
    )
    # Do not remove punctuation, decimal points, or thin chart lines by automatic opening.
    artifact("final_binary.png", binary)
    report["skipped_unsafe_operations"] = {
        "internal_fold_recovery": "Boundary flattening cannot recover arbitrary internal folds or occluded text.",
        "glare_inpainting": "Missing text cannot be reconstructed reliably without inventing content.",
        "wiener_deconvolution": "No measured point spread function.",
        "fft_notch": "Periodic table/chart content cannot reliably be separated from screen moire.",
        "unverified_180_rotation": "Rotate only with sufficient OSD/readability evidence or explicit user override.",
        "binary_opening_despeckle": "Could delete decimal points, punctuation and thin graphic lines.",
        "upscale": "Interpolation does not restore missing information; no unconditional upscaling.",
    }
    report["warnings"].append(
        "Curvature, clipping, glare, strong blur and screen moire may remain; visual review required."
    )
    report["output_metrics"] = diagnostics(im)
    return im, binary


def _compact_scan_report(report: dict[str, Any]) -> dict[str, Any]:
    o = report["reading_orientation"]
    out = dict(
        page=page_summary(report["page_detection"]),
        applied=[
            s["name"]
            for s in report["stages"]
            if s["applied"] and s["name"] not in ("corners", "grayscale", "sauvola")
        ],
        clockwise=o["clockwise"],
        orientation=o["reason"],
    )
    for s in report["stages"]:
        if s["name"] == "deskew" and s["applied"]:
            out["deskew_deg"] = round(float(s["parameters"]["angle"]), 2)
        if s["name"] == "illumination" and s["applied"]:
            out["gamma"] = round(float(s["parameters"]["gamma"]), 4)
    return out


def preprocess_rgb(
    image: np.ndarray,
    info: dict | None = None,
    *,
    orientation: str = "geometry",
    max_side: int = 0,
    rotate: int | None = None,
    osd_min_confidence: float = 15.0,
    full_report: bool = False,
) -> np.ndarray:
    image = as_rgb(image)
    if orientation not in ("geometry", "auto", "osd", "off", "ensemble"):
        raise ValueError("Unsupported orientation mode")
    if rotate not in (None, 0, 90, 180, 270) or max_side < 0:
        raise ValueError("Invalid rotation or maximum side")
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    report = dict(input_metrics=diagnostics(bgr), stages=[], warnings=[])

    def record(
        name, output, applied=True, reason="", visualization=False, description="", **parameters
    ):
        report["stages"].append(
            dict(
                name=name,
                applied=bool(applied),
                reason=reason,
                visualization=visualization,
                description=description,
                parameters=parameters,
                size_wh=[output.shape[1], output.shape[0]],
            )
        )

    args = SimpleNamespace(
        orientation=orientation,
        max_side=max_side,
        rotate=rotate,
        osd_min_confidence=osd_min_confidence,
    )
    corrected, _ = _pipeline_bgr(bgr, args, report, record, lambda *unused: None)
    if info is not None:
        info.update(report if full_report else _compact_scan_report(report))
        if not any(
            step["applied"] and step["name"] not in ("corners", "grayscale", "sauvola")
            for step in report["stages"]
        ):
            info["skipped"] = "No supported color correction; input pixels preserved"
    return cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)
