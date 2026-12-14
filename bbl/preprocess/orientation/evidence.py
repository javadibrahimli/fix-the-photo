from __future__ import annotations

from contextlib import contextmanager

import cv2
import numpy as np

from ..imaging import sauvola, small

PAPER_FILTER = 0.0


@contextmanager
def paper_background(level: float):
    global PAPER_FILTER
    old, PAPER_FILTER = PAPER_FILTER, level
    try:
        yield
    finally:
        PAPER_FILTER = old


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
    if PAPER_FILTER:
        # characters must sit on a bright background; wood grain and shadows do not
        k = max(15, d // 40) | 1
        background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
        bright = background >= PAPER_FILTER * np.percentile(background, 95)
        cx = centers[:, 0].astype(int).clip(0, gray.shape[1] - 1)
        cy = centers[:, 1].astype(int).clip(0, gray.shape[0] - 1)
        keep &= bright[cy, cx]
    return (keep[labels].astype(np.uint8) * 255), centers[keep], stats[keep]
