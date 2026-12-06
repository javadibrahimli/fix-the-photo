"""Scan corrections for the evaluation harness (implementations in bbl/preprocess/scan.py).

Each one isolates a single effect so that results can be attributed:

    crop          crop to the detected page box, no warp (control for zoom)
    rectify       perspective warp of the detected page, aspect from the quad
    rectify_a4    as rectify, snapped to the A4 ratio when the quad looks like a full sheet
    orient        classical quarter-turn orientation correction, no OCR
    orient_auto   local Tesseract orientation when available; classical fallback
    scan          the full classical pipeline (geometry + orientation + conditional photometry)
    scan_ocr      as scan, but reading direction may come from an installed Tesseract
                  (Tesseract 4+ is a neural OCR engine, so this variant is not purely classical)

Corrections chain with "+", e.g. "rectify+orient". OpenCV is imported lazily.
"""

import numpy as np

from . import register


@register("crop")
def crop(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import crop_rgb

    return crop_rgb(image, info)


@register("rectify")
def rectify(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import rectify_rgb

    return rectify_rgb(image, info, aspect="quad")


@register("rectify_a4")
def rectify_a4(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import rectify_rgb

    return rectify_rgb(image, info, aspect="a4")


@register("orient")
def orient(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import orient_rgb

    return orient_rgb(image, info, orientation_mode="geometry")


@register("orient_auto")
def orient_auto(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import orient_rgb

    return orient_rgb(image, info, orientation_mode="auto")


@register("scan")
def scan(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import preprocess_rgb

    return preprocess_rgb(image, info, orientation="geometry")


@register("scan_ocr")
def scan_ocr(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import preprocess_rgb

    return preprocess_rgb(image, info, orientation="auto")
