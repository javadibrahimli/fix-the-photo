"""Thin RGB adapters; the complete implementation is in src/document_preprocessing.py."""

import numpy as np

from . import register


@register("scan")
def scan(image: np.ndarray, info: dict) -> np.ndarray:
    """Classical scan pipeline; unresolved reading directions are left unchanged."""
    from src.document_preprocessing import preprocess_rgb

    return preprocess_rgb(image, info, orientation="geometry")


@register("scan_reading")
def scan_reading(image: np.ndarray, info: dict) -> np.ndarray:
    """Explicit hybrid variant using installed Tesseract for reading direction."""
    from src.document_preprocessing import preprocess_rgb

    return preprocess_rgb(image, info, orientation="auto")


@register("scan_crop")
def scan_crop(image: np.ndarray, info: dict) -> np.ndarray:
    """Matched crop-only control: the same accepted page, without a homography."""
    from src.document_preprocessing import crop_rgb

    return crop_rgb(image, info)
