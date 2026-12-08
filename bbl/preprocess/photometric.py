from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from .imaging import small, u8


def noise_sigma(gray: np.ndarray) -> float:
    # Immerkær high-pass estimate restricted to weak-gradient pixels.
    g = gray.astype(np.float32)
    response = cv2.filter2D(g, -1, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]))
    grad = cv2.magnitude(cv2.Sobel(g, -1, 1, 0), cv2.Sobel(g, -1, 0, 1))
    values = response[grad <= np.percentile(grad, 35)]
    return float(np.median(np.abs(values)) / 0.67449 / 6) if values.size else 0.0


def bilateral_denoise(image: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    result = image.copy()
    filtered = cv2.bilateralFilter(image, 5, min(25.0, sigma * 2), 3.0)
    result[valid] = filtered[valid]
    return result


def exposure_gamma(image: np.ndarray, valid: np.ndarray) -> tuple[float, dict]:
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    paper = valid & (hsv[..., 1] < 45) & (hsv[..., 2] > 100)
    count = int(paper.sum())
    if count < max(64, int(valid.sum() * 0.05)):
        return 1.0, dict(reason="insufficient_paper_samples", sample_pixels=count)
    reference = float(np.percentile(hsv[..., 2][paper], 75))
    gamma = float(np.clip(np.log(225 / 255) / np.log(min(reference, 254) / 255), 0.95, 1.0))
    if gamma > 0.995:
        gamma = 1.0
    return gamma, dict(
        reason="global_exposure_only" if gamma < 1 else "exposure_sufficient",
        sample_pixels=count,
        paper_reference=reference,
        target=225,
    )


def normalize_illumination(image: np.ndarray, valid: np.ndarray, gamma: float) -> np.ndarray:
    if not 0.95 <= gamma <= 1.0:
        raise ValueError("Global exposure gamma must be between 0.95 and 1.0")
    if gamma == 1:
        return image.copy()
    lut = np.rint(255 * (np.arange(256, dtype=np.float64) / 255) ** gamma).astype(np.uint8)
    result = image.copy()
    result[valid] = cv2.LUT(image, lut)[valid]
    return result


def adjust_tone(
    image: np.ndarray, valid: np.ndarray, gamma: float = 1.0, clahe: bool = False
) -> np.ndarray:
    if gamma != 1.0 and clahe:
        raise ValueError("Choose gamma or CLAHE, not both")
    if gamma == 1.0 and not clahe:
        return image.copy()
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lum = lab[..., 0]
    corrected = (
        cv2.createCLAHE(clipLimit=1.5, tileGridSize=(8, 8)).apply(lum)
        if clahe
        else u8(255 * (lum.astype(np.float32) / 255) ** gamma)
    )
    lab[..., 0][valid] = corrected[valid]
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    result[~valid] = image[~valid]
    return result


def unsharp_luminance(image: np.ndarray, valid: np.ndarray) -> np.ndarray:
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lum = lab[..., 0].astype(np.float32)
    detail = lum - cv2.GaussianBlur(lum, (0, 0), 1.0)
    corrected = u8(lum + 0.35 * np.where(np.abs(detail) > 3, detail, 0))
    lab[..., 0][valid] = corrected[valid]
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    result[~valid] = image[~valid]
    return result


def diagnostics(im: np.ndarray) -> dict[str, Any]:
    gray = cv2.cvtColor(small(im, 1000), cv2.COLOR_BGR2GRAY)
    return dict(
        size_wh=[im.shape[1], im.shape[0]],
        gray_mean=float(gray.mean()),
        percentile_range=float(np.percentile(gray, 95) - np.percentile(gray, 5)),
        laplacian_variance=float(cv2.Laplacian(gray, cv2.CV_32F).var()),
        noise_sigma=noise_sigma(gray),
        white_clip_fraction=float(np.mean(gray >= 254)),
        black_clip_fraction=float(np.mean(gray <= 1)),
    )
