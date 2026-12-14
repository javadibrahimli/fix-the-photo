from __future__ import annotations

import math

import cv2
import numpy as np

from .imaging import order_quad

SCREEN_MIN_AREA = 0.02
SCREEN_MIN_AREA_AT_FRAME = 0.15
SCREEN_MAX_AREA = 0.9
SCREEN_FILL_RANGE = (0.93, 1.07)
SCREEN_MAX_DARK_RATIO = 0.55
SCREEN_MIN_STEP = 60
SCREEN_MAX_OUTER_EDGES = 0.04
SCREEN_MIN_SIDE = 0.25
SCREEN_OPEN_CAP_ANGLES = (70, 110)
SCREEN_OPEN_CAP_REACH = 0.25
SCREEN_AMBIGUOUS_AREA = 0.5
LOG: list | None = None  # set to [] to record every candidate (tuning only)


def _inside(p: np.ndarray, w: int, h: int) -> np.ndarray:
    return (p[:, 0] >= 0) & (p[:, 0] < w) & (p[:, 1] >= 0) & (p[:, 1] < h)


def _side(a, b, inward, background, edges, d) -> dict | None:
    h, w = background.shape
    xy = a + (b - a) * np.linspace(0.08, 0.92, 80)[:, None]
    inner = np.rint(xy + inward * max(4, 0.015 * d)).astype(int)
    outer = np.rint(xy - inward * max(4, 0.015 * d)).astype(int)
    far = np.concatenate([np.rint(xy - inward * f * d).astype(int) for f in (0.02, 0.03, 0.04)])
    valid = _inside(outer, w, h)
    if valid.mean() < 0.6:
        return None  # the side lies on the image frame
    inner = np.clip(inner, [0, 0], [w - 1, h - 1])
    far = far[_inside(far, w, h)]
    s = dict(
        inner=float(np.median(background[inner[valid, 1], inner[valid, 0]])),
        outer=float(np.median(background[outer[valid, 1], outer[valid, 0]])),
        texture=float(np.mean(edges[far[:, 1], far[:, 0]] > 0)) if len(far) else 0.0,
    )
    out = -np.asarray(inward, np.float64)
    with np.errstate(divide="ignore"):
        tx = np.where(out[0] > 0, (w - 1 - xy[:, 0]) / out[0], np.where(out[0] < 0, -xy[:, 0] / out[0], np.inf))
        ty = np.where(out[1] > 0, (h - 1 - xy[:, 1]) / out[1], np.where(out[1] < 0, -xy[:, 1] / out[1], np.inf))
    s["reach"] = float(np.max(np.minimum(tx, ty)) / (w if abs(out[0]) > abs(out[1]) else h))
    s["out"] = out
    s["dark"] = bool(
        s["outer"] <= SCREEN_MAX_DARK_RATIO * s["inner"]
        and s["inner"] - s["outer"] >= SCREEN_MIN_STEP
        and s["texture"] <= SCREEN_MAX_OUTER_EDGES
    )
    return s


def _normal(a, b, toward) -> np.ndarray:
    n = np.array([a[1] - b[1], b[0] - a[0]], np.float64)
    n /= max(np.linalg.norm(n), 1e-6)
    return n if n @ (toward - (a + b) / 2) >= 0 else -n


def _sides(q, background, edges, d) -> list[dict | None]:
    center = q.mean(axis=0)
    return [_side(a, b, _normal(a, b, center), background, edges, d) for a, b in zip(q, np.roll(q, -1, axis=0))]


def _mask_fill(mask: np.ndarray, q: np.ndarray) -> float:
    inside = np.zeros_like(mask)
    cv2.fillConvexPoly(inside, np.int32(np.rint(q)), 1)
    return float(np.mean(mask[inside > 0] > 0)) if inside.any() else 0.0


def _closable(caps: list[int], sides: list) -> bool:
    if len(caps) == 2 and (caps[1] - caps[0]) % 2:
        return False
    return len(caps) <= 2 and all(sides[i]["reach"] <= SCREEN_OPEN_CAP_REACH for i in caps)


def _extend_to_frame(q, sides, caps, w, h) -> np.ndarray | None:
    # an open side (bright on both sides, near the frame) is moved onto the frame, so nothing beyond it is cut
    lines = [np.cross([*a, 1.0], [*b, 1.0]) for a, b in zip(q, np.roll(q, -1, axis=0))]
    out = np.asarray(q, np.float64).copy()
    for i in caps:
        o = sides[i]["out"]
        if abs(o[1]) >= abs(o[0]):
            frame = np.array([0.0, 1.0, 0.0 if o[1] < 0 else -(h - 1.0)])
        else:
            frame = np.array([1.0, 0.0, 0.0 if o[0] < 0 else -(w - 1.0)])
        for corner, line in ((i, lines[i - 1]), ((i + 1) % 4, lines[(i + 1) % 4])):
            p = np.cross(line, frame)
            if abs(p[2]) < 1e-9:
                return None
            out[corner] = p[:2] / p[2]
    if np.any(out < -2) or np.any(out[:, 0] > w + 1) or np.any(out[:, 1] > h + 1):
        return None
    out = np.float32(np.clip(out, 0, [w - 1, h - 1]))
    return out if cv2.isContourConvex(out.reshape(4, 1, 2)) else None


def _corner_angles(q: np.ndarray) -> list[float]:
    out = []
    for i in range(4):
        u, v = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
        c = u @ v / max(np.linalg.norm(u) * np.linalg.norm(v), 1e-6)
        out.append(math.degrees(math.acos(float(np.clip(c, -1, 1)))))
    return out


def _hull_quad(contour: np.ndarray) -> np.ndarray | None:
    hull = cv2.convexHull(contour)
    perimeter = cv2.arcLength(hull, True)
    for eps in (0.01, 0.02, 0.035, 0.05):
        poly = cv2.approxPolyDP(hull, eps * perimeter, True)
        if len(poly) == 4:
            return order_quad(poly) if cv2.isContourConvex(poly) else None
    return None


def _fit_sides(q: np.ndarray, contour: np.ndarray, d: int) -> np.ndarray:
    # refit each side to the region outline, undoing corners cut by the polygon approximation
    points = contour.reshape(-1, 2).astype(np.float32)
    lines = []
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        line = np.cross([*a, 1.0], [*b, 1.0])
        for band in (0.03, 0.01):
            v = b - a
            t = ((points - a) @ v) / max(float(v @ v), 1e-6)
            dist = np.abs(points @ line[:2] + line[2]) / max(np.hypot(*line[:2]), 1e-6)
            near = points[(t > 0.1) & (t < 0.9) & (dist < band * d)]
            if len(near) < 20:
                return q
            vx, vy, x, y = cv2.fitLine(near, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            line = np.array([-vy, vx, vy * x - vx * y], np.float64)
        lines.append(line)
    corners = []
    for i in range(4):
        p = np.cross(lines[i - 1], lines[i])
        if abs(p[2]) < 1e-9:
            return q
        corners.append(p[:2] / p[2])
    out = np.float32(corners)
    if np.max(np.linalg.norm(out - q, axis=1)) > 0.05 * d or not cv2.isContourConvex(out.reshape(4, 1, 2)):
        return q
    return out


def _side_pair_quads(contour, background, edges, d) -> list[np.ndarray]:
    poly = cv2.approxPolyDP(contour, max(3.0, 0.008 * d), True).reshape(-1, 2).astype(np.float64)
    dark = []
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        length = float(np.linalg.norm(b - a))
        if length < SCREEN_MIN_SIDE * d:
            continue
        n = np.array([a[1] - b[1], b[0] - a[0]]) / length
        probe = (a + b) / 2 + 2 * n
        if cv2.pointPolygonTest(poly.astype(np.float32), (float(probe[0]), float(probe[1])), False) < 0:
            n = -n
        s = _side(a, b, n, background, edges, d)
        if s is not None and s["dark"]:
            dark.append((a, b, (b - a) / length, length))
    quads = []
    for i in range(len(dark)):
        for j in range(i + 1, len(dark)):
            (a1, b1, u1, l1), (a2, b2, u2, l2) = dark[i], dark[j]
            if u1 @ u2 <= -0.95 and min(l1, l2) >= 0.5 * max(l1, l2):
                quads.append(np.float32([a1, b1, a2, b2]))
    return quads


def screen_window(work: np.ndarray, edges: np.ndarray) -> dict | None:
    h, w = work.shape[:2]
    d = min(h, w)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    k = max(9, int(0.02 * max(h, w)) | 1)
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    lo, hi = np.percentile(background, [10, 90])
    openings = (7, max(9, int(0.03 * d) | 1), max(9, int(0.07 * d) | 1))
    found = []
    for t in np.linspace(lo, hi, 7)[1:-1]:
        bright = (background > t).astype(np.uint8) * 255
        for size in openings:
            mask = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((size, size), np.uint8))
            contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            for contour in contours:
                area = cv2.contourArea(contour)
                if not SCREEN_MIN_AREA * h * w <= area <= SCREEN_MAX_AREA * h * w:
                    continue
                proposals = []
                q = _hull_quad(contour)
                if q is not None:
                    q = _fit_sides(q, contour, d)
                    proposals.append((q, area / max(cv2.contourArea(q), 1.0), False))
                if area >= SCREEN_MIN_AREA_AT_FRAME * h * w:
                    for q in _side_pair_quads(contour, background, edges, d):
                        q = _fit_sides(order_quad(q), contour, d)
                        if not cv2.isContourConvex(q.reshape(4, 1, 2)):
                            continue
                        proposals.append((q, _mask_fill(mask, q), True))
                for q, fill, paired in proposals:
                    sides = _sides(q, background, edges, d)
                    caps = [i for i, s in enumerate(sides) if s is not None and not s["dark"]]
                    extended = bool(caps) and paired and _closable(caps, sides)
                    if extended:
                        q = _extend_to_frame(q, sides, caps, w, h)
                        if q is None:
                            continue
                        fill = _mask_fill(mask, q)
                        sides = _sides(q, background, edges, d)
                    real = [s for s in sides if s is not None]
                    dark = [s for s in real if s["dark"]]
                    quad_area = cv2.contourArea(q)
                    angles = _corner_angles(q)
                    ok = (
                        SCREEN_FILL_RANGE[0] <= fill <= SCREEN_FILL_RANGE[1]
                        and quad_area <= SCREEN_MAX_AREA * h * w
                        and len(dark) >= 2
                        and len(dark) == len(real)
                        and (len(dark) == 4 or quad_area >= SCREEN_MIN_AREA_AT_FRAME * h * w)
                        and (
                            not extended
                            or SCREEN_OPEN_CAP_ANGLES[0] <= min(angles)
                            and max(angles) <= SCREEN_OPEN_CAP_ANGLES[1]
                        )
                    )
                    rec = dict(q=q, threshold=float(t), opening=size, area=quad_area / (h * w), fill=fill,
                               paired=paired, extended=extended, sides=sides, ok=ok,
                               score=1 - max(s["outer"] / max(s["inner"], 1) for s in dark) if dark else 0.0)
                    if LOG is not None:
                        LOG.append(rec)
                    if ok:
                        found.append(rec)
    if not found:
        return None
    found.sort(key=lambda r: -r["area"])
    best = found[0]
    for other in found[1:]:
        center = other["q"].mean(axis=0)
        separate = cv2.pointPolygonTest(best["q"], (float(center[0]), float(center[1])), False) < 0
        if separate and other["area"] >= SCREEN_AMBIGUOUS_AREA * best["area"]:
            return None
    return best
