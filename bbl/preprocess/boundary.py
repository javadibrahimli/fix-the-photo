"""Localize straight paper edges on the original pixel grid."""

import cv2
import numpy as np


def _fit_side(gray, a, b, radius):
    # Sample normal profiles at equal intervals. Each contributes at most one
    # point, so a small area of dense text cannot dominate the line fit.
    v = b - a
    normal = np.array([-v[1], v[0]]) / np.linalg.norm(v)
    base = a + np.linspace(0.05, 0.95, 96)[:, None] * v
    offsets = np.arange(-radius - 2, radius + 3)
    grid = np.float32(base[:, None] + offsets[None, :, None] * normal)
    values = cv2.remap(gray, grid, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    # Signed step, dark surround to light paper. Ignore ink edges with
    # no sustained contrast and interpolate the peak to subpixel precision.
    values = cv2.GaussianBlur(values.astype(float), (5, 1), 1.0)
    response = values[:, 4:] - values[:, :-4]
    rows = np.arange(len(base))
    peak = response.argmax(axis=1)
    valid = (peak > 0) & (peak < 2 * radius) & (response[rows, peak] >= 14)
    valid &= np.median(values[:, -3:], axis=1) - np.median(values[:, :3], axis=1) >= 12
    if valid.sum() < 48:
        return None
    i, j = rows[valid], peak[valid]
    lo, mid, hi = response[i, j - 1], response[i, j], response[i, j + 1]
    delta = (hi - lo) / np.maximum(2 * (2 * mid - lo - hi), 1)
    pts = base[i] + (j - radius + delta)[:, None] * normal
    vx, vy, x, y = cv2.fitLine(np.float32(pts), cv2.DIST_WELSCH, 0, 0.01, 0.01).ravel()
    n = np.array([-vy, vx], float)
    c = n @ [x, y]
    residual = np.abs(pts @ n - c)
    support = np.zeros(len(base), bool)
    support[i] = residual <= max(1.5, 0.18 * radius)
    # Require distributed agreement to preserve curved or partly hidden edges.
    if support.mean() < 0.55 or support.reshape(4, -1).mean(axis=1).min() < 0.3:
        return None
    if np.max(np.abs(np.array([a, b]) @ n - c)) > radius:
        return None
    return np.r_[n, -c]


def localize_edges(image: np.ndarray, corners: np.ndarray) -> tuple[np.ndarray, int]:
    """Intersect supported lines, keeping the original line on weak sides."""
    h, w = image.shape[:2]
    radius = max(5, min(24, round(0.012 * min(h, w))))
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    lines = []
    count = 0
    for a, b in zip(corners, np.roll(corners, -1, axis=0)):
        line = _fit_side(gray, a, b, radius)
        if line is None:
            line = np.cross(np.r_[a, 1.0], np.r_[b, 1.0])
        else:
            count += 1
        lines.append(line)
    if not count:
        return corners, 0
    points = np.cross(np.roll(lines, 1, axis=0), lines)
    if np.any(abs(points[:, 2]) < 1e-6):
        return corners, 0
    q = points[:, :2] / points[:, 2:]
    if (
        np.max(np.linalg.norm(q - corners, axis=1)) > 1.5 * radius
        or not cv2.isContourConvex(np.float32(q))
        or np.any(q < -0.5)
        or np.any(q > [w - 0.5, h - 0.5])
    ):
        return corners, 0
    return q.clip([0, 0], [w - 1, h - 1]), count


def contrast_page(work: np.ndarray, gray: np.ndarray) -> np.ndarray | None:
    """Recover a closed, straight page even when global thresholding fails."""
    from .imaging import order_quad

    h, w = gray.shape
    # Suppress print before looking for weak edges on unevenly lit paper.
    k = max(5, round(0.018 * min(h, w)) | 1)
    bg = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    edges = cv2.Canny(cv2.GaussianBlur(bg, (5, 5), 1), 12, 36)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
    contours = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]
    for c in sorted(contours, key=cv2.contourArea, reverse=True)[:12]:
        area = cv2.contourArea(c)
        if area < 0.16 * h * w:
            break
        hull = cv2.convexHull(c)
        poly = cv2.approxPolyDP(hull, 0.018 * cv2.arcLength(hull, True), True)
        if len(poly) != 4 or not 0.9 < area / max(1, cv2.contourArea(poly)) < 1.1:
            continue
        q = order_quad(poly)
        if np.min(q) < 3 or np.any(q > [w - 4, h - 4]):
            continue
        sides = np.roll(q, -1, axis=0) - q
        lengths = np.linalg.norm(sides, axis=1)
        if lengths.min() < 0.2 * min(h, w):
            continue
        unit = sides / lengths[:, None]
        if np.max(abs((unit * np.roll(unit, 1, axis=0)).sum(axis=1))) > 0.7:
            continue
        fitted, supported = localize_edges(work, q)
        if supported == 4:
            return fitted
    return None
