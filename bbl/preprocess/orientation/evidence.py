from __future__ import annotations

import cv2
import numpy as np

from ..imaging import sauvola, small


def text_evidence(im: np.ndarray, side: int = 1300) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    work = small(im, side)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    binary, _ = sauvola(gray, 41, 0.15)
    ink = (binary == 0).astype(np.uint8) * 255
    d = min(gray.shape)
    long = max(35, d // 12)
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, long), np.uint8))
    rules |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((long, 1), np.uint8))
    ink[rules > 0] = 0
    n, labels, stats, centers = cv2.connectedComponentsWithStats(ink, 8)
    widths, heights, areas = stats[:, 2], stats[:, 3], stats[:, 4]
    keep = (
        (widths >= 2)
        & (heights >= 2)
        & (widths <= 0.075 * d)
        & (heights <= 0.075 * d)
        & (areas >= 6)
        & (areas <= max(100, 0.0012 * d * d))
        & (widths / heights.clip(1) > 0.15)
        & (widths / heights.clip(1) < 6)
    )
    keep[0] = False
    return (keep[labels].astype(np.uint8) * 255), centers[keep], stats[keep]
