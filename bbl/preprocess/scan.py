"""Classical document scanning: page detection, perspective, orientation, enhancement.

Author of the algorithms: Deniz Karhan. Everything here is classical image
processing (OpenCV / NumPy); no learned model is used. The optional Tesseract
reader in `reading_orientation(mode="auto")` is the only exception and is kept
out of the purely classical corrections.

Corrections registered for the evaluation harness live in
bbl/preprocess/document_scan.py; scripts/scan_demo.py renders per-stage
before/after panels for visual inspection.
"""

from __future__ import annotations

import csv
import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np


def u8(a: np.ndarray) -> np.ndarray:
    return np.rint(np.clip(a, 0, 255)).astype(np.uint8)


def small(im: np.ndarray, side: int) -> np.ndarray:
    h, w = im.shape[:2]
    s = min(1.0, side / max(h, w))
    return cv2.resize(
        im, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA
    )


def write(path: Path, im: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), im, [cv2.IMWRITE_PNG_COMPRESSION, 2]):
        raise OSError(f"Cannot write {path}")



def order_quad(points: np.ndarray) -> np.ndarray:
    q = np.asarray(points, np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    if (q[1, 0] - q[0, 0]) * (q[2, 1] - q[1, 1]) - (q[1, 1] - q[0, 1]) * (q[2, 0] - q[1, 0]) < 0:
        q = q[[0, 3, 2, 1]]
    return q.copy()


# Candidate page quadrilaterals are ranked by a weighted sum of these features
# (each roughly in [0, 1]); the best one is accepted above PAGE_ACCEPT_SCORE unless
# a distinct runner-up is within PAGE_AMBIGUITY_MARGIN. The current weights and
# thresholds were tuned on dev and frozen before evaluation on the main subset.
PAGE_SCORE_WEIGHTS = dict(support=0.30, contrast=0.40, area=0.40, border=-0.30, paper=0.30)
PAGE_ACCEPT_SCORE = 0.85
PAGE_AMBIGUITY_MARGIN = 0.075
CANDIDATE_LOG: list | None = None  # set to [] to record every candidate (tuning only)


def _recover_silhouette(work: np.ndarray, outline: list) -> np.ndarray | None:
    h, w = work.shape[:2]
    # Small color graph-cut recovers shadowed paper excluded by a brightness
    # threshold. The silhouette seeds the cut; no dataset-specific points.
    gc_image = small(work, 500)
    gh, gw = gc_image.shape[:2]
    scale_xy = np.array([gw / w, gh / h])
    seed = np.zeros((gh, gw), np.uint8)
    cv2.fillPoly(seed, [np.int32(np.array(outline) * scale_xy)], 255)
    hull = np.zeros_like(seed)
    cv2.fillConvexPoly(
        hull, cv2.convexHull(np.int32(np.array(outline) * scale_xy)), 255
    )
    labels = np.full(seed.shape, cv2.GC_BGD, np.uint8)
    labels[cv2.dilate(hull, np.ones((15, 15), np.uint8)) > 0] = cv2.GC_PR_BGD
    labels[hull > 0] = cv2.GC_PR_FGD
    labels[cv2.erode(seed, np.ones((9, 9), np.uint8)) > 0] = cv2.GC_FGD
    if np.any(labels == cv2.GC_BGD) and np.any(labels == cv2.GC_FGD):
        cv2.setRNGSeed(0)  # Reproducible GMM initialization in CLI and RGB adapter.
        cv2.grabCut(
            gc_image,
            labels,
            None,
            np.zeros((1, 65)),
            np.zeros((1, 65)),
            3,
            cv2.GC_INIT_WITH_MASK,
        )
        recovered = np.isin(labels, [cv2.GC_FGD, cv2.GC_PR_FGD]).astype(np.uint8)
        contours, _ = cv2.findContours(recovered, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if contours:
            c = max(contours, key=cv2.contourArea)
            area_ratio = cv2.contourArea(c) / max(float(np.count_nonzero(seed)), 1)
            if 0.85 < area_ratio < 1.18:
                return c.reshape(-1, 2)[:: max(1, len(c) // 800)] / scale_xy
    return None


def detect_page(
    im: np.ndarray, *, refine_silhouette: bool = True, defer_mask: Callable | None = None
) -> tuple[dict[str, Any], np.ndarray]:
    """Multi-Canny + brightness/saturation contours. Scores are NOT probabilities.

    Four supported edges, inside/outside contrast and geometric validity are
    required. Distinct similar-scoring candidates cause abstention.
    """
    work = small(im, 1000)
    h, w = work.shape[:2]
    d = min(h, w)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1)

    def contours(binary):
        return cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)[0]

    def canny_source(pair):
        low, high = pair
        e = cv2.Canny(blur, low, high)
        closed = cv2.morphologyEx(e, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        return e, contours(closed), f"canny_{low}_{high}"

    # Preserve source order: the first accepted candidate wins a duplicate key.
    sources = []
    with ThreadPoolExecutor(max_workers=3) as pool:
        canny = pool.map(canny_source, [(25, 75), (50, 150), (90, 220)])
        saturation = cv2.extractChannel(cv2.cvtColor(work, cv2.COLOR_BGR2HSV), 1)
        neutral = cv2.compare(saturation, 65, cv2.CMP_LT)
        otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        thresholds = [max(65.0, otsu * f) for f in (0.70, 0.80, 0.90, 1.0, 1.1)]

        def paper_source(threshold):
            bright = cv2.threshold(gray, threshold, 255, cv2.THRESH_BINARY)[1]
            paper = cv2.bitwise_and(bright, neutral)
            closed = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
            return contours(closed), f"paper_{threshold:.1f}"

        papers = pool.map(paper_source, thresholds)
        edges = np.zeros_like(gray)
        for e, outlines, name in canny:
            edges |= e
            sources.append((outlines, name))
        sources.extend(papers)
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    # Paper-like pixels (bright, unsaturated) for the inner-band check of each side.
    paper_like = (gray > max(65.0, otsu * 0.9)) & (neutral != 0)
    candidates = []
    seen = set()
    samples = np.linspace(0.05, 0.95, 100)[:, None]
    for outlines, method in sources:
        for contour in sorted(outlines, key=cv2.contourArea, reverse=True)[:25]:
            if cv2.contourArea(contour) < h * w * 0.15:
                continue
            hull = cv2.convexHull(contour)
            separation = None
            for curve in [contour, hull]:
                perimeter = cv2.arcLength(curve, True)
                for eps in [0.008, 0.015, 0.025, 0.04]:
                    poly = cv2.approxPolyDP(curve, eps * perimeter, True)
                    if len(poly) != 4 or not cv2.isContourConvex(poly):
                        continue
                    q = order_quad(poly)
                    key = tuple(np.rint(q / 4).astype(int).ravel())
                    if key in seen:
                        continue
                    area = cv2.contourArea(q) / (w * h)
                    sides = np.linalg.norm(np.roll(q, -1, axis=0) - q, axis=1)
                    if not 0.15 <= area <= 0.985 or min(sides) < 0.16 * d:
                        continue
                    # Check the actual contour against four straight sides.
                    points = (
                        (hull if method.startswith("paper_") else contour)
                        .reshape(-1, 2)
                        .astype(np.float32)
                    )
                    residuals = []
                    for a, b in zip(q, np.roll(q, -1, axis=0)):
                        v = b - a
                        t = np.clip(((points - a) @ v) / max(float(v @ v), 1e-6), 0, 1)
                        residuals.append(np.linalg.norm(points - (a + t[:, None] * v), axis=1))
                    boundary_error = float(np.percentile(np.min(residuals, axis=0), 90) / d)
                    if boundary_error > (0.085 if method.startswith("paper_") else 0.025):
                        continue
                    angles = []
                    for i in range(4):
                        a, b = q[i - 1] - q[i], q[(i + 1) % 4] - q[i]
                        angles.append(
                            math.degrees(
                                math.acos(
                                    float(
                                        np.clip(
                                            a @ b / (np.linalg.norm(a) * np.linalg.norm(b)),
                                            -1,
                                            1,
                                        )
                                    )
                                )
                            )
                        )
                    if min(angles) < 28 or max(angles) > 152:
                        continue
                    support, contrast, paper_band = [], [], []
                    center = q.mean(axis=0)
                    for a, b in zip(q, np.roll(q, -1, axis=0)):
                        xy = a + (b - a) * samples
                        indices = np.rint(xy).astype(int)
                        indices[:, 0] = indices[:, 0].clip(0, w - 1)
                        indices[:, 1] = indices[:, 1].clip(0, h - 1)
                        support.append(
                            float(
                                np.mean(distance[indices[:, 1], indices[:, 0]] < max(2, 0.005 * d))
                            )
                        )
                        normal = center - (a + b) / 2
                        normal /= max(np.linalg.norm(normal), 1e-6)
                        # Just inside a true page edge there is paper; inside an edge
                        # that belongs to the background (a table, a wall) there is not.
                        band = np.rint(xy + normal * max(6, 0.03 * d)).astype(int)
                        band[:, 0] = band[:, 0].clip(0, w - 1)
                        band[:, 1] = band[:, 1].clip(0, h - 1)
                        paper_band.append(float(np.mean(paper_like[band[:, 1], band[:, 0]])))
                        if method.startswith("paper_"):
                            continue  # Contrast comes from the silhouette rings.
                        inner = np.rint(xy + normal * max(4, 0.015 * d)).astype(int)
                        outer = np.rint(xy - normal * max(4, 0.015 * d)).astype(int)
                        valid = (
                            (outer[:, 0] >= 0)
                            & (outer[:, 0] < w)
                            & (outer[:, 1] >= 0)
                            & (outer[:, 1] < h)
                        )
                        if valid.sum() > 30:
                            inner[:, 0] = inner[:, 0].clip(0, w - 1)
                            inner[:, 1] = inner[:, 1].clip(0, h - 1)
                            contrast.append(
                                float(
                                    np.median(
                                        gray[inner[valid, 1], inner[valid, 0]].astype(float)
                                        - gray[outer[valid, 1], outer[valid, 0]].astype(float)
                                    )
                                )
                            )
                    if method.startswith("paper_"):
                        # A folded sheet has curved sides: validate its actual silhouette,
                        # rather than demanding that the corner chords coincide with edges.
                        # Multiple polygon tolerances can share one contour.
                        if separation is None:
                            silhouette = np.zeros_like(gray)
                            cv2.drawContours(silhouette, [contour], -1, 255, cv2.FILLED)
                            inside = cv2.erode(silhouette, np.ones((11, 11), np.uint8))
                            outside = cv2.dilate(silhouette, np.ones((11, 11), np.uint8))
                            inner_ring = (silhouette > 0) & (inside == 0)
                            outer_ring = (outside > 0) & (silhouette == 0)
                            if np.count_nonzero(inner_ring) < 50 or np.count_nonzero(outer_ring) < 50:
                                continue
                            separation = float(np.median(gray[inner_ring])) - float(
                                np.median(gray[outer_ring])
                            )
                        fill_ratio = cv2.contourArea(contour) / max(cv2.contourArea(q), 1)
                        if separation < 12 or not 0.80 < fill_ratio < 1.18:
                            continue
                        support = [float(np.exp(-boundary_error / 0.25))] * 4
                        contrast = [separation]
                    elif min(support) < 0.40 or not contrast or np.median(contrast) < 5:
                        continue
                    # Explicit border penalty reduces image-frame and cropped-page detections.
                    border = np.mean(
                        (q[:, 0] < 3) | (q[:, 0] > w - 4) | (q[:, 1] < 3) | (q[:, 1] > h - 4)
                    )
                    features = dict(
                        support=float(np.mean(support)),
                        contrast=float(np.clip(np.median(contrast) / 65, 0, 1)),
                        area=float(np.sqrt(area)),
                        border=float(border),
                        paper=float(min(paper_band)),
                    )
                    score = sum(PAGE_SCORE_WEIGHTS[k] * v for k, v in features.items())
                    seen.add(key)
                    candidates.append(
                        dict(
                            corners=q.tolist(),
                            score=float(score),
                            features=features,
                            method=method,
                            area_fraction=float(area),
                            boundary_p90_fraction=boundary_error,
                            side_support=support,
                            contrast=float(np.median(contrast)),
                            silhouette=contour.reshape(-1, 2)[
                                :: max(1, len(contour) // 600)
                            ].tolist(),
                        )
                    )
    if CANDIDATE_LOG is not None:
        CANDIDATE_LOG.append(
            dict(scale=[im.shape[1] / w, im.shape[0] / h], d=d,
                 candidates=[dict(corners=c["corners"], features=c["features"]) for c in candidates])
        )
    candidates.sort(key=lambda c: -c["score"])
    distinct = []
    for c in candidates:
        if all(
            np.mean(np.linalg.norm(np.array(c["corners"]) - np.array(old["corners"]), axis=1)) / d
            > 0.065
            for old in distinct
        ):
            distinct.append(c)
    best = distinct[0] if distinct else None
    ambiguous = bool(
        best and len(distinct) > 1 and best["score"] - distinct[1]["score"] < PAGE_AMBIGUITY_MARGIN
    )
    found = bool(best and best["score"] >= PAGE_ACCEPT_SCORE and not ambiguous)
    refinement = dict(applied=False, reason="no_accepted_page")
    if found:
        q = np.float32(best["corners"])
        if best["method"].startswith("paper_"):
            refinement = dict(applied=False, reason="curved_silhouette_corners_preserved")
        else:
            q, refinement = refine_boundary(q, edges)
        best["corners"] = q.tolist()
    if found and refine_silhouette:
        if defer_mask is not None:
            defer_mask(work, best["silhouette"])
        else:
            recovered = _recover_silhouette(work, best["silhouette"])
            if recovered is not None:
                best["silhouette"] = recovered.tolist()
                refinement["silhouette"] = "bounded_color_graph_cut_500px_3_iterations"
    factor = np.array([im.shape[1] / w, im.shape[0] / h])
    for c in distinct:
        # OpenCV resize uses pixel-center mapping, rather than a bare scale.
        c["silhouette"] = ((np.array(c["silhouette"]) + 0.5) * factor - 0.5).tolist()
        c["corners"] = ((np.array(c["corners"]) + 0.5) * factor - 0.5).tolist()
    result = dict(
        found=found,
        reason="accepted"
        if found
        else "ambiguous"
        if ambiguous
        else "insufficient_boundary_evidence",
        score=best["score"] if best else 0.0,
        corners=best["corners"] if found else [],
        top_candidates=distinct[:3],
        silhouette=best["silhouette"] if found else [],
        score_is_probability=False,
        corner_refinement=refinement,
        coordinate_frame="EXIF-oriented input pixel centers; cyclic TL,TR,BR,BL",
        limitations=[
            "Internal rectangular panels can imitate page boundaries.",
            "Planar homography does not correct curved paper or recover physical aspect ratio.",
        ],
    )
    return result, edges


def boundary_dewarp(
    source: np.ndarray, image: np.ndarray, matrix: np.ndarray, contour: list
) -> tuple[np.ndarray, dict, np.ndarray | None]:
    """Boundary-guided Coons patch approximation, with no learned model.

    Four cubic boundary offsets vanish at the corners. A positive sampled
    Jacobian is required; the inverse homography maps the patch into the source.
    This cannot infer arbitrary internal folds from a single photograph.
    """
    skipped = dict(applied=False, reason="insufficient_curved_boundary_evidence")
    if len(contour) < 16:
        return image, skipped, None
    h, w = image.shape[:2]
    points = cv2.perspectiveTransform(np.float32(contour)[None], matrix)[0]
    x, y = points[:, 0] / (w - 1), points[:, 1] / (h - 1)
    distances = np.array([abs(y), abs(x - 1), abs(y - 1), abs(x)])
    assignments = distances.argmin(axis=0)
    coefficients = []
    for side in range(4):
        t = x if side in (0, 2) else y
        offset = y - (side == 2) if side in (0, 2) else x - (side == 1)
        keep = (assignments == side) & (t > 0.03) & (t < 0.97) & (abs(offset) < 0.12)
        # Bin medians suppress contour teeth caused by printed letters/shadows.
        ts, values = [], []
        for a in np.linspace(0.04, 0.88, 13):
            selected = keep & (t >= a) & (t < a + 0.08)
            if selected.any():
                ts.append(float(np.median(t[selected])))
                values.append(float(np.median(offset[selected])))
        if len(ts) < 6 or max(ts) - min(ts) < 0.60:
            return image, skipped, None
        ts = np.array(ts)
        basis = np.column_stack([ts * (1 - ts) * ts**k for k in range(3)])
        coef = np.linalg.lstsq(basis, values, rcond=None)[0]
        residual = np.median(abs(basis @ coef - values))
        if residual > 0.018:
            return image, dict(applied=False, reason="boundary_fit_inconsistent"), None
        coefficients.append(coef)

    def maps(height, width):
        v, u = np.mgrid[0 : 1 : complex(height), 0 : 1 : complex(width)].astype(np.float32)

        def curve(t, c):
            return t * (1 - t) * (c[0] + c[1] * t + c[2] * t * t)

        top, right, bottom, left = coefficients
        return (
            u + (1 - u) * curve(v, left) + u * curve(v, right),
            v + (1 - v) * curve(u, top) + v * curve(u, bottom),
        )

    mx, my = maps(65, 65)
    yy, xx = np.mgrid[0:1:65j, 0:1:65j]
    displacement = float(np.max(np.hypot(mx - xx, my - yy)))
    dxdy, dxdx = np.gradient(mx, 1 / 64)
    dydy, dydx = np.gradient(my, 1 / 64)
    jacobian = dxdx * dydy - dxdy * dydx
    if displacement < 0.006:
        return image, dict(applied=False, reason="approximately_planar_boundary"), None
    if displacement > 0.12 or jacobian.min() < 0.35:
        return image, dict(applied=False, reason="unsafe_displacement_or_foldover"), None
    mx, my = maps(h, w)
    coords = np.stack([mx * (w - 1), my * (h - 1)], axis=-1)
    source_coords = cv2.perspectiveTransform(coords, np.linalg.inv(matrix)).astype(np.float32)
    valid = (
        (source_coords[..., 0] >= 0)
        & (source_coords[..., 0] <= source.shape[1] - 1)
        & (source_coords[..., 1] >= 0)
        & (source_coords[..., 1] <= source.shape[0] - 1)
    )
    if valid.mean() < 0.995:
        return image, dict(applied=False, reason="source_bounds_exceeded"), None
    result = cv2.remap(
        source,
        source_coords[..., 0],
        source_coords[..., 1],
        cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )
    support = np.zeros(source.shape[:2], np.uint8)
    cv2.fillPoly(support, [np.rint(contour).astype(np.int32)], 255)
    valid &= (
        cv2.remap(
            support,
            source_coords[..., 0],
            source_coords[..., 1],
            cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
        )
        > 0
    )
    result[~valid] = 255
    return (
        result,
        dict(
            applied=True,
            reason="boundary_guided_coons_patch",
            coefficients=[c.tolist() for c in coefficients],
            coefficient_order=["top_y", "right_x", "bottom_y", "left_x"],
            basis="t*(1-t)*[1,t,t^2]; normalized coordinates",
            inverse_planar_matrix=np.linalg.inv(matrix).tolist(),
            output_size_wh=[w, h],
            maximum_normalized_displacement=displacement,
            minimum_sampled_jacobian=float(jacobian.min()),
            limitation="Approximate boundary flattening; internal folds and lost detail remain.",
        ),
        valid,
    )


def refine_boundary(q: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    """Welsch robust line fit in narrow edge bands; bounded intersections.

    The proposal remains unchanged if four sides are not independently supported,
    if intersections drift too far, or if edge agreement decreases.
    """
    yy, xx = np.nonzero(edges)
    points = np.column_stack((xx, yy)).astype(np.float32)
    d = min(edges.shape)
    lines = []
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        v = b - a
        length = np.linalg.norm(v)
        t = ((points - a) @ v) / max(float(v @ v), 1e-6)
        perpendicular = np.abs((points[:, 0] - a[0]) * v[1] - (points[:, 1] - a[1]) * v[0]) / length
        pts = points[(t > 0.06) & (t < 0.94) & (perpendicular < max(2.0, 0.006 * d))]
        if len(pts) < 25:
            return q, dict(applied=False, reason="insufficient_edge_band_points")
        vx, vy, x, y = cv2.fitLine(pts, cv2.DIST_WELSCH, 0, 0.01, 0.01).ravel()
        lines.append(np.array([-vy, vx, vy * x - vx * y], np.float64))
    corners = []
    for i in range(4):
        point = np.cross(lines[i - 1], lines[i])
        if abs(point[2]) < 1e-6:
            return q, dict(applied=False, reason="parallel_sides")
        corners.append(point[:2] / point[2])
    refined = np.float32(corners)
    shift = np.linalg.norm(refined - q, axis=1)
    h, w = edges.shape
    if (
        max(shift) > 0.018 * d
        or not cv2.isContourConvex(refined.reshape(4, 1, 2))
        or np.any(refined < 0)
        or np.any(refined[:, 0] > w - 1)
        or np.any(refined[:, 1] > h - 1)
    ):
        return q, dict(applied=False, reason="intersection_displacement_or_bounds")
    dist = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)

    def residual(poly):
        vals = []
        for a, b in zip(poly, np.roll(poly, -1, axis=0)):
            xy = np.rint(a + (b - a) * np.linspace(0.05, 0.95, 100)[:, None]).astype(int)
            vals.extend(dist[xy[:, 1], xy[:, 0]].tolist())
        return float(np.mean(np.minimum(vals, 8)))

    before, after = residual(q), residual(refined)
    accepted = after < before - 0.03
    return (refined if accepted else q), dict(
        applied=accepted,
        method="Welsch robust side fitting / line intersections",
        edge_residual_before=before,
        edge_residual_after=after,
        max_shift_analysis_px=float(max(shift)),
    )


def quarter_turn(im: np.ndarray, clockwise: int) -> tuple[np.ndarray, np.ndarray]:
    h, w = im.shape[:2]
    clockwise %= 360
    matrices = {
        0: np.eye(3),
        90: np.array([[0, -1, h - 1], [1, 0, 0], [0, 0, 1.0]]),
        180: np.array([[-1, 0, w - 1], [0, -1, h - 1], [0, 0, 1.0]]),
        270: np.array([[0, 1, 0], [-1, 0, w - 1], [0, 0, 1.0]]),
    }
    return np.rot90(im, -(clockwise // 90)).copy(), matrices[clockwise]


def text_evidence(im: np.ndarray, side: int = 1300) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reject long rules and large chart fills before estimating text direction."""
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


def axis_orientation(im: np.ndarray) -> dict[str, Any]:
    """Connected-character neighbor alignments + projection concentration.

    Resolves only a horizontal/vertical AXIS; the 180 degree ambiguity remains.
    """
    mask, centers, stats = text_evidence(im)
    count = len(centers)
    info = dict(
        method="connected_components_and_projection",
        components=count,
        semantic_direction_resolved=False,
        clockwise=0,
        accepted=False,
    )
    if count < 30:
        info["reason"] = "insufficient_character_components"
        return info
    # Bound pairwise work for large pages without bias toward the first rows.
    if count > 1200:
        indices = np.linspace(0, count - 1, 1200).astype(int)
        centers, stats = centers[indices], stats[indices]
    delta = centers[:, None, :] - centers[None, :, :]
    dx, dy = np.abs(delta[..., 0]), np.abs(delta[..., 1])
    scale = max(3.0, float(np.median(np.minimum(stats[:, 2], stats[:, 3]))))
    radius = min(70.0, 6 * scale)
    horizontal = (dx > scale * 0.65) & (dx < radius) & (dy < scale * 0.65)
    vertical = (dy > scale * 0.65) & (dy < radius) & (dx < scale * 0.65)
    # At most two nearest aligned neighbors per character reduce dense-table bias.
    hdist = np.min(np.where(horizontal, dx, np.inf), axis=1)
    vdist = np.min(np.where(vertical, dy, np.inf), axis=1)
    hs = float(np.sum(scale / (hdist + scale)))
    vs = float(np.sum(scale / (vdist + scale)))
    yy, xx = np.nonzero(mask)
    crop = mask[yy.min() : yy.max() + 1, xx.min() : xx.max() + 1]

    def energy(profile):
        smooth = cv2.GaussianBlur(
            profile.astype(np.float32).reshape(-1, 1), (1, 0), scale * 0.6
        ).ravel()
        return float(np.mean(smooth**2) / (np.mean(smooth) ** 2 + 1e-6))

    row_energy = energy(np.sum(crop > 0, axis=1))
    col_energy = energy(np.sum(crop > 0, axis=0))
    ratio = (vs + 0.01) / (hs + 0.01)
    accepted = (
        ratio > 1.55
        and col_energy > row_energy * 1.12
        and np.isfinite(vdist).sum() > len(centers) * 0.55
    )
    info.update(
        horizontal_neighbor_support=hs,
        vertical_neighbor_support=vs,
        row_energy=row_energy,
        column_energy=col_energy,
        vertical_to_horizontal_ratio=ratio,
        clockwise=90 if accepted else 0,
        accepted=bool(accepted),
        reason="vertical_text_axis_rotate_90_direction_ambiguous"
        if accepted
        else "horizontal_or_ambiguous_axis",
    )
    return info


# Minimum |direction score| and number of characters with same-line neighbours
# before an up/down decision is taken. Tuned on rotated clean images outside the
# evaluation subset (scripts/eval_orientation.py), not on the test photos.
DIRECTION_MIN_SCORE = 0.20
DIRECTION_MIN_CHARS = 30
DIRECTION_SIDE = 1300  # analysis resolution (longer side, pixels)


def text_direction(im: np.ndarray) -> dict[str, Any]:
    """Upright versus upside-down for horizontal text lines, from glyph geometry only.

    Latin letters and digits stand on a common baseline: their bottoms are
    aligned, while ascenders, capitals, digits and the low tops of punctuation
    make the top edge of a line ragged. Descenders (g, j, p, q, y) are rarer.
    So, among characters on the same line, tops scatter more than bottoms; a half
    turn swaps the two. score = (top scatter - bottom scatter) / (sum), in
    [-1, 1]; positive means upright.
    """
    _, centers, stats = text_evidence(im, DIRECTION_SIDE)
    n = len(stats)
    out = dict(components=n, used=0, score=0.0, accepted=False)
    if n < DIRECTION_MIN_CHARS:
        return dict(out, reason="insufficient_character_components")
    if n > 1500:
        keep = np.linspace(0, n - 1, 1500).astype(int)
        centers, stats = centers[keep], stats[keep]
    # i/j dots, periods, commas and hyphens float between the guide lines; drop them.
    unit = float(np.median(stats[:, 3]))
    glyph = stats[:, 3] >= 0.6 * unit
    centers, stats = centers[glyph], stats[glyph]
    top = stats[:, 1].astype(float)
    height = stats[:, 3].astype(float)
    bottom = top + height
    cx = centers[:, 0]
    # Same line: strong vertical overlap and horizontally close (the character itself included).
    overlap = np.minimum(bottom[:, None], bottom[None, :]) - np.maximum(top[:, None], top[None, :])
    same = (np.abs(cx[:, None] - cx[None, :]) < 4 * unit) & (
        overlap > 0.5 * np.minimum(height[:, None], height[None, :])
    )
    used = same.sum(axis=1) >= 4
    if used.sum() < DIRECTION_MIN_CHARS:
        return dict(out, used=int(used.sum()), reason="too_few_characters_on_shared_lines")
    same = same[used]
    ref_top = np.nanmedian(np.where(same, top[None, :], np.nan), axis=1)
    ref_bottom = np.nanmedian(np.where(same, bottom[None, :], np.nan), axis=1)
    top_scatter = np.minimum(np.abs(top[used] - ref_top), unit).sum()
    bottom_scatter = np.minimum(np.abs(bottom[used] - ref_bottom), unit).sum()
    score = float((top_scatter - bottom_scatter) / max(top_scatter + bottom_scatter, 1e-6))
    accepted = abs(score) >= DIRECTION_MIN_SCORE
    return dict(
        out,
        used=int(used.sum()),
        score=score,
        accepted=bool(accepted),
        reason=("upright" if score > 0 else "upside_down") if accepted else "weak_direction_evidence",
    )


PUNCT_MIN_VOTES = 4
PUNCT_MIN_AGREEMENT = 0.8
PUNCT_AXIS_WEIGHT = 5.0
AXIS_MIN_RELATIVE_MARGIN = 0.30


def punctuation_votes(im: np.ndarray) -> dict[str, int]:
    scale = DIRECTION_SIDE / max(im.shape[:2])
    interpolation = cv2.INTER_CUBIC if scale > 1 else cv2.INTER_AREA
    work = cv2.resize(im, None, fx=scale, fy=scale, interpolation=interpolation)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY) if work.ndim == 3 else work
    binary, _ = sauvola(gray, 41, 0.15)
    ink = (binary == 0).astype(np.uint8) * 255
    d = min(gray.shape)
    long = max(35, d // 12)
    rules = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((1, long), np.uint8))
    rules |= cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((long, 1), np.uint8))
    ink[rules > 0] = 0
    stats = cv2.connectedComponentsWithStats(ink, 8)[2][1:]
    out = dict(up=0, down=0)
    x0, y0, w, h = (stats[:, k].astype(float) for k in range(4))
    area = stats[:, 4].astype(float)
    x1, y1 = x0 + w, y0 + h
    charlike = (
        (h >= 4) & (w >= 2) & (h <= 0.075 * d) & (w <= 0.075 * d)
        & (w / h.clip(1) > 0.15) & (w / h.clip(1) < 6) & (area >= 6)
    )
    if charlike.sum() < 10:
        return out
    unit = float(np.median(h[charlike]))
    glyph = charlike & (h >= 0.6 * unit)
    mark = (
        (h >= 0.12 * unit) & (h < 0.5 * unit) & (w < 0.7 * unit)
        & (w <= 2.0 * h) & (h <= 2.5 * w) & (area >= 3)
    )
    gi, mi = np.flatnonzero(glyph), np.flatnonzero(mark)
    if len(mi) == 0 or len(gi) < 2:
        return out
    gx0, gx1, gy0, gy1, gh = x0[gi], x1[gi], y0[gi], y1[gi], h[gi]
    mx0, mx1, my0, my1 = x0[mi], x1[mi], y0[mi], y1[mi]
    mcy = (my0 + my1) / 2
    partner = (glyph | mark) & (w < 1.5 * unit)
    x_overlap = (x0[None, :] < mx1[:, None]) & (x1[None, :] > mx0[:, None])
    gap = np.maximum(y0[None, :] - my1[:, None], my0[:, None] - y1[None, :])
    stacked = x_overlap & partner[None, :] & (gap < 0.8 * unit)
    stacked[np.arange(len(mi)), mi] = False
    spans = (mcy[:, None] > gy0[None, :] - 0.35 * gh[None, :]) & (
        mcy[:, None] < gy1[None, :] + 0.35 * gh[None, :]
    )
    left_gap = mx0[:, None] - gx1[None, :]
    right_gap = gx0[None, :] - mx1[:, None]
    left_ok = spans & (left_gap > -0.15 * unit) & (left_gap < unit)
    right_ok = spans & (right_gap > -0.15 * unit) & (right_gap < unit)
    left = np.where(left_ok, left_gap, np.inf).argmin(axis=1)
    right = np.where(right_ok, right_gap, np.inf).argmin(axis=1)
    valid = left_ok.any(axis=1) & right_ok.any(axis=1) & ~stacked.any(axis=1)
    lt, lb, rt, rb = gy0[left], gy1[left], gy0[right], gy1[right]
    valid &= np.minimum(lb, rb) - np.maximum(lt, rt) > 0.5 * np.minimum(lb - lt, rb - rt)
    top, bottom = (lt + rt) / 2, (lb + rb) / 2
    position = (mcy - top) / np.maximum(bottom - top, 1)
    out["up"] = int((valid & (position > 0.65)).sum())
    out["down"] = int((valid & (position < 0.35)).sum())
    return out


def punctuation_decides(votes: dict[str, int]) -> bool:
    n = votes["up"] + votes["down"]
    return n >= PUNCT_MIN_VOTES and abs(votes["up"] - votes["down"]) >= PUNCT_MIN_AGREEMENT * n


BAR_MIN_COUNT = 3
BAR_MIN_SCORE = 0.5
BAR_MIN_SPREAD = 0.1


def bar_direction(im: np.ndarray) -> dict[str, Any]:
    scale = 1000 / max(im.shape[:2])
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR
    work = cv2.resize(im, None, fx=scale, fy=scale, interpolation=interpolation)
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    mask = ((hsv[..., 1] > 60) & (hsv[..., 2] > 40)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask, 8)[2][1:]
    h_img, w_img = mask.shape
    x, y, w, h, area = (stats[:, k].astype(float) for k in range(5))
    keep = (
        (area > 0.0004 * h_img * w_img)
        & (area / np.maximum(w * h, 1) > 0.7)
        & (w < 0.9 * w_img)
        & (h < 0.9 * h_img)
    )
    x, y, w, h = x[keep], y[keep], w[keep], h[keep]
    out = dict(bars=int(len(x)), score=0.0, spread=0.0, accepted=False)
    if len(x) < BAR_MIN_COUNT:
        return out

    def mad(v):
        return float(np.median(np.abs(v - np.median(v))))

    if w.std() / w.mean() <= h.std() / h.mean():
        anchored, free, length = mad(y + h), mad(y), float(np.median(h))
    else:
        anchored, free, length = mad(x), mad(x + w), float(np.median(w))
    score = (free - anchored) / max(free + anchored, 1e-6)
    spread = max(free, anchored) / max(length, 1.0)
    accepted = abs(score) >= BAR_MIN_SCORE and spread >= BAR_MIN_SPREAD
    return dict(out, score=round(float(score), 3), spread=round(float(spread), 3), accepted=accepted)


def classical_orientation(
    im: np.ndarray, *, axis_hint: dict[str, Any] | None = None
) -> dict[str, Any]:
    turned_im = quarter_turn(im, 90)[0]
    # The four views are read-only and use independent OpenCV buffers.
    with ThreadPoolExecutor(max_workers=3) as pool:
        other = pool.submit(text_direction, turned_im)
        dots = pool.submit(punctuation_votes, im)
        other_dots = pool.submit(punctuation_votes, turned_im)
        as_is = text_direction(im)
        axis_info = axis_orientation(im) if axis_hint is None else axis_hint
        turned, p_as_is, p_turned = other.result(), dots.result(), other_dots.result()
    axis_hint_used = bool(axis_info["accepted"])
    evidence = [
        d["used"] * abs(d["score"]) + PUNCT_AXIS_WEIGHT * abs(p["up"] - p["down"])
        for d, p in ((as_is, p_as_is), (turned, p_turned))
    ]
    vertical = (
        axis_info["clockwise"] == 90 if axis_hint_used else evidence[1] > evidence[0]
    )
    base, direction, punct = (90, turned, p_turned) if vertical else (0, as_is, p_as_is)
    evidence_total = sum(evidence)
    axis_margin = abs(evidence[0] - evidence[1]) / evidence_total if evidence_total else 0.0
    if not axis_hint_used and evidence_total and axis_margin < AXIS_MIN_RELATIVE_MARGIN:
        return dict(
            clockwise=0,
            resolved=False,
            reason="ambiguous_orientation_axis",
            cue=None,
            vertical_axis=bool(vertical),
            direction_score=round(direction["score"], 3),
            punctuation=[punct["up"], punct["down"]],
            bars=None,
            axis_evidence=[round(e, 1) for e in evidence],
            axis_hint_used=False,
            direction=direction,
        )
    if direction["accepted"]:
        cue, upright = "glyphs", direction["score"] > 0
    elif punctuation_decides(punct):
        cue, upright = "punctuation", punct["up"] > punct["down"]
    else:
        bars = bar_direction(turned_im if vertical else im)
        if bars["accepted"]:
            cue, upright = "bars", bars["score"] > 0
        else:
            cue, upright = None, True
    resolved = cue is not None
    clockwise = (base if upright else (base + 180) % 360) if resolved else 0
    if resolved:
        reason = "upright" if clockwise == 0 else f"rotate_{clockwise}"
    else:
        reason = direction["reason"]
    return dict(
        clockwise=clockwise,
        resolved=resolved,
        reason=reason,
        cue=cue,
        vertical_axis=bool(vertical),
        direction_score=round(direction["score"], 3),
        punctuation=[punct["up"], punct["down"]],
        bars=bars["score"] if cue == "bars" else None,
        axis_evidence=[round(e, 1) for e in evidence],
        axis_hint_used=axis_hint_used,
        direction=direction,
    )


def parse_osd(output: str) -> dict[str, Any] | None:
    values = dict(re.findall(r"^([^:\n]+):\s*(.+)$", output, re.MULTILINE))
    if "Rotate" not in values or "Orientation confidence" not in values:
        return None
    return dict(
        clockwise=int(values["Rotate"]) % 360,
        confidence=float(values["Orientation confidence"]),
        script=values.get("Script", "unknown"),
    )


def score_ocr_tsv(output: str) -> dict[str, Any]:
    """Orientation evidence only; discard text, ignore tiny fragments and symbols."""
    score, tokens, alpha_chars, numeric_chars = 0.0, 0, 0, 0
    for row in csv.DictReader(output.splitlines(), delimiter="\t"):
        if row.get("level") != "5":
            continue
        try:
            confidence = float(row.get("conf", "-1"))
        except ValueError:
            continue
        text = (row.get("text") or "").strip()
        alnum = "".join(c for c in text if c.isalnum())
        if confidence < 55 or len(alnum) < 2 or len(alnum) / max(1, len(text)) < 0.65:
            continue
        alphabetic = sum(c.isalpha() for c in alnum)
        digits = sum(c.isdigit() for c in alnum)
        score += min(len(alnum), 12) * (confidence / 100) ** 2
        tokens += 1
        alpha_chars += alphabetic
        numeric_chars += digits
    return dict(score=score, tokens=tokens, alpha_chars=alpha_chars, numeric_chars=numeric_chars)


def ocr_orientation(im: np.ndarray, executable: str) -> dict[str, Any]:
    """Small installed eng reader, bounded probe; no transcription is retained.

    Sparse text at four exact rotations is compared, with a winner margin and
    minimum evidence. OSD is preferred when already confident.
    """
    probe = small(im, 1400)
    _, _, stats = text_evidence(probe)
    char_height = float(np.median(np.maximum(stats[:, 2], stats[:, 3]))) if len(stats) else 14.0
    # Interpolation helps the installed reader on tiny labels; it adds no detail.
    factor = min(3.0, max(1.0, 24 / max(char_height, 3)), 2000 / max(probe.shape[:2]))
    if factor > 1.05:
        probe = cv2.resize(probe, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(probe, cv2.COLOR_BGR2GRAY)
    scores = []
    with tempfile.TemporaryDirectory(prefix="document-direction-") as temp:
        file = (Path(temp) / "probe.png").resolve()
        for clockwise in [0, 90, 180, 270]:
            rotated, _ = quarter_turn(gray, clockwise)
            write(file, rotated)
            try:
                run = subprocess.run(
                    [
                        executable,
                        str(file),
                        "stdout",
                        "-l",
                        "eng",
                        "--oem",
                        "1",
                        "--psm",
                        "11",
                        "--dpi",
                        "150",
                        "tsv",
                    ],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=5,
                    env=dict(os.environ, OMP_THREAD_LIMIT="1"),
                )
                evidence = (
                    score_ocr_tsv(run.stdout)
                    if run.returncode == 0
                    else dict(score=0.0, tokens=0, alpha_chars=0, numeric_chars=0)
                )
                scores.append(dict(clockwise=clockwise, returncode=run.returncode, **evidence))
            except subprocess.TimeoutExpired:
                scores.append(
                    dict(
                        clockwise=clockwise,
                        score=0.0,
                        tokens=0,
                        alpha_chars=0,
                        numeric_chars=0,
                        timeout=True,
                    )
                )
    scores.sort(key=lambda c: -c["score"])
    best, second = scores[:2]
    ratio = (best["score"] + 1) / (second["score"] + 1)
    accepted = (
        best["tokens"] >= 5
        and best["score"] >= 12
        and ratio >= 1.5
        and (best["alpha_chars"] >= 12 or best["numeric_chars"] >= 18)
    )
    return dict(
        accepted=bool(accepted),
        clockwise=best["clockwise"],
        candidates=scores,
        winner_ratio=ratio,
        method="tesseract_four_rotation_readability",
        text_retained=False,
        reason="readability_margin_accepted"
        if accepted
        else "insufficient_or_competing_text_evidence",
    )


def reading_orientation(
    im: np.ndarray, mode: str = "auto", min_confidence: float = 15.0
) -> dict[str, Any]:
    """Installed OSD + optional small OCR direction check; no downloads."""
    axis = axis_orientation(im)
    result = dict(
        method="none",
        clockwise=0,
        semantic_direction_resolved=False,
        axis=axis,
        reason="orientation_disabled" if mode == "off" else "no_reliable_semantic_evidence",
    )
    if mode == "off":
        return result
    executable = shutil.which("tesseract")
    if mode in ("auto", "osd") and executable:
        try:
            # OSD accepts a filename reliably; stdin handling differs by Tesseract build.
            with tempfile.TemporaryDirectory(prefix="document-osd-") as temp:
                file = Path(temp) / "orientation.png"
                write(file, small(im, 1800))
                env = dict(os.environ, OMP_THREAD_LIMIT="1")
                run = subprocess.run(
                    [
                        executable,
                        str(file.resolve()),
                        "stdout",
                        "--psm",
                        "0",
                        "-l",
                        "osd",
                        "--dpi",
                        "150",
                    ],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=8,
                    env=env,
                )
            parsed = parse_osd(run.stdout)
            result["osd"] = dict(
                available=True,
                returncode=run.returncode,
                result=parsed,
                diagnostic=run.stderr[-350:],
                minimum_confidence=min_confidence,
            )
            if run.returncode == 0 and parsed and parsed["confidence"] >= min_confidence:
                result.update(
                    method="tesseract_osd",
                    clockwise=parsed["clockwise"],
                    semantic_direction_resolved=True,
                    reason="osd_confidence_accepted",
                )
                return result
        except (OSError, subprocess.TimeoutExpired) as e:
            result["osd"] = dict(available=True, diagnostic=str(e))
    elif mode in ("auto", "osd"):
        result["osd"] = dict(
            available=False,
            diagnostic="tesseract executable not installed; no download attempted",
        )
    if mode == "auto" and executable and axis["components"] >= 30:
        try:
            evidence = ocr_orientation(im, executable)
            result["readability"] = evidence
            if evidence["accepted"]:
                result.update(
                    method=evidence["method"],
                    clockwise=evidence["clockwise"],
                    semantic_direction_resolved=True,
                    reason=evidence["reason"],
                )
                return result
        except OSError as e:
            result["readability"] = dict(accepted=False, diagnostic=str(e))
    classical = classical_orientation(im, axis_hint=axis)
    result["classical"] = {k: v for k, v in classical.items() if k != "direction"}
    result["classical"]["direction_used"] = classical["direction"]["used"]
    if classical["resolved"]:
        result.update(
            method="classical_text_direction",
            clockwise=classical["clockwise"],
            semantic_direction_resolved=True,
            reason=classical["reason"],
        )
    elif axis["accepted"]:
        # Do not silently choose between upright and upside down text.
        # Expose both candidates without choosing a potentially upside-down result.
        result["possible_clockwise_rotations"] = [90, 270]
        result.update(
            method=axis["method"],
            clockwise=0,
            reason="vertical_axis_detected_semantic_direction_unresolved",
        )
    return result


def projection_skew(gray: np.ndarray) -> tuple[float, dict[str, Any]]:
    """Coarse-to-fine projection derivative energy on character components."""
    mask, centers, _ = text_evidence(gray)
    info = dict(method="coarse_to_fine_text_projection", components=len(centers), accepted=False)
    if len(centers) < 35:
        return 0.0, dict(info, reason="insufficient_character_components")
    mask = small(mask, 700)
    h, w = mask.shape

    def energy(angle):
        mat = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), float(angle), 1)
        rotated = cv2.warpAffine(mask, mat, (w, h), flags=cv2.INTER_NEAREST)
        profile = np.sum(rotated > 0, axis=1).astype(float)
        return float(np.sum(np.diff(profile) ** 2) / (np.sum(profile) + 1))

    coarse = np.arange(-8.0, 8.01, 0.5)
    scores = np.array([energy(a) for a in coarse])
    best = float(coarse[np.argmax(scores)])
    fine = np.arange(best - 0.45, best + 0.451, 0.1)
    fine_scores = np.array([energy(a) for a in fine])
    angle = float(fine[np.argmax(fine_scores)])
    baseline, peak = energy(0), float(max(fine_scores))
    gain = peak / max(baseline, 1e-6)
    accepted = abs(angle) >= 0.25 and abs(angle) < 7.75 and gain > 1.15
    info.update(
        accepted=bool(accepted),
        angle=angle,
        baseline_energy=baseline,
        peak_energy=peak,
        improvement_ratio=gain,
        reason="projection_peak_accepted" if accepted else "weak_or_negligible_peak",
    )
    return angle if accepted else 0.0, info


def perspective(
    im: np.ndarray, corners: np.ndarray, max_side: int
) -> tuple[np.ndarray, np.ndarray]:
    q = order_quad(corners)
    lengths = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    w, h = max(lengths[0], lengths[2]), max(lengths[1], lengths[3])
    scale = min(1.0, max_side / max(w, h))
    w, h = max(2, round(w * scale)), max(2, round(h * scale))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(q, dst)
    return cv2.warpPerspective(
        im, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    ), matrix


def estimate_skew(gray: np.ndarray) -> tuple[float, dict[str, Any]]:
    """Robust Hough consensus; does not guess semantic reading direction."""
    g = small(gray, 1000)
    lines = cv2.HoughLinesP(
        cv2.Canny(g, 50, 150),
        1,
        np.pi / 720,
        40,
        minLineLength=max(25, min(g.shape) // 12),
        maxLineGap=12,
    )
    angles, weights = [], []
    if lines is not None:
        for x1, y1, x2, y2 in lines.reshape(-1, 4):
            angle = math.degrees(math.atan2(y2 - y1, x2 - x1))
            angle = (angle + 45) % 90 - 45
            if abs(angle) <= 12:
                angles.append(angle)
                weights.append(math.hypot(x2 - x1, y2 - y1))
    if len(angles) < 6:
        return 0.0, dict(reason="insufficient_lines", lines=len(angles))
    a, wt = np.array(angles), np.array(weights)
    indices = np.argsort(a)
    median = float(a[indices[np.searchsorted(np.cumsum(wt[indices]), wt.sum() / 2)]])
    inliers = np.abs(a - median) < 1.5
    consensus = float(wt[inliers].sum() / wt.sum())
    accepted = inliers.sum() >= 5 and consensus >= 0.7 and 0.25 <= abs(median) <= 10
    return median if accepted else 0.0, dict(
        reason="accepted" if accepted else "weak_consensus_or_negligible",
        angle=median,
        consensus=consensus,
        lines=len(a),
    )


def robust_skew(gray: np.ndarray) -> tuple[float, dict[str, Any]]:
    with ThreadPoolExecutor(max_workers=1) as pool:
        lines = pool.submit(estimate_skew, gray)
        projection_angle, projection = projection_skew(gray)
        hough_angle, hough = lines.result()
    if projection_angle:
        if hough_angle and abs(projection_angle - hough_angle) > 1.0:
            return 0.0, dict(reason="projection_hough_disagree", projection=projection, hough=hough)
        return projection_angle, dict(reason="text_projection", projection=projection, hough=hough)
    return hough_angle, dict(
        reason="hough_consensus" if hough_angle else "insufficient_or_negligible",
        projection=projection,
        hough=hough,
    )


def rotate_expand(im: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = im.shape[:2]
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = math.ceil(w * c + h * s), math.ceil(h * c + w * s)
    m[:, 2] += [(nw - w) / 2, (nh - h) / 2]
    return cv2.warpAffine(
        im, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)
    ), np.vstack([m, [0, 0, 1]])


def noise_sigma(gray: np.ndarray) -> float:
    # Immerkær high-pass estimate restricted to weak-gradient pixels.
    g = gray.astype(np.float32)
    response = cv2.filter2D(g, -1, np.float32([[1, -2, 1], [-2, 4, -2], [1, -2, 1]]))
    grad = cv2.magnitude(cv2.Sobel(g, -1, 1, 0), cv2.Sobel(g, -1, 0, 1))
    values = response[grad <= np.percentile(grad, 35)]
    return float(np.median(np.abs(values)) / 0.67449 / 6) if values.size else 0.0


def sauvola(gray: np.ndarray, window: int = 41, k: float = 0.2) -> tuple[np.ndarray, int]:
    """T=m*(1+k*(s/R-1)); local moments via O(N) separable box filters."""
    window = max(3, min(window, min(gray.shape) // 2 * 2 - 1)) | 1
    f = gray.astype(np.float32)
    mean = cv2.boxFilter(f, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    square = cv2.boxFilter(f * f, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(square - mean * mean, 0))
    threshold = mean * (1 + k * (std / 128.0 - 1))
    return np.where(f > threshold, 255, 0).astype(np.uint8), window


def bilateral_denoise(image: np.ndarray, valid: np.ndarray, sigma: float) -> np.ndarray:
    """Suppress estimated noise while retaining text and chart boundaries."""
    result = image.copy()
    filtered = cv2.bilateralFilter(image, 5, min(25.0, sigma * 2), 3.0)
    result[valid] = filtered[valid]
    return result


def exposure_gamma(image: np.ndarray, valid: np.ndarray) -> tuple[float, dict]:
    """Estimate one mild global adjustment from bright, low-saturation pixels."""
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
    """One pointwise LUT for every channel/pixel; no spatial filtering or local gain.

    Gamma is limited to [0.95, 1]. Black and white endpoints remain unchanged.
    Shadows and texture are retained rather than reconstructed or locally flattened.
    """
    if not 0.95 <= gamma <= 1.0:
        raise ValueError("Global exposure gamma must be between 0.95 and 1.0")
    if gamma == 1:
        return image.copy()
    lut = np.rint(255 * (np.arange(256, dtype=np.float64) / 255) ** gamma).astype(np.uint8)
    result = image.copy()
    cv2.copyTo(cv2.LUT(image, lut), valid.astype(np.uint8), result)
    return result


def adjust_tone(
    image: np.ndarray, valid: np.ndarray, gamma: float = 1.0, clahe: bool = False
) -> np.ndarray:
    """Select one Lab-L adjustment, preserving the supplied support mask."""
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
    """Small thresholded unsharp mask; this is not blur deconvolution."""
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


def _pipeline_bgr(
    im: np.ndarray,
    args: SimpleNamespace,
    report: dict,
    stage: Callable,
    artifact: Callable,
    *,
    mask_pool: ThreadPoolExecutor | None = None,
) -> tuple[np.ndarray, np.ndarray | None]:
    """One shared execution path for the file CLI and the RGB evaluation API."""
    source_image = im  # perspective() creates a separate image before masking
    initial = report["input_metrics"]
    color_only = mask_pool is not None
    pending_mask = None

    def defer_mask(work, outline):
        nonlocal pending_mask
        # Keep the original detector coordinates until GrabCut has finished.
        scale = np.array([im.shape[1] / work.shape[1], im.shape[0] / work.shape[0]])
        pending_mask = mask_pool.submit(_recover_silhouette, work, outline), scale

    page, edges = detect_page(im, defer_mask=defer_mask if color_only else None)
    report["page_detection"] = page
    if not color_only:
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
    orientation = (
        dict(
            method="user",
            clockwise=args.rotate,
            semantic_direction_resolved=True,
            reason="explicit_user_override",
        )
        if args.rotate is not None
        else reading_orientation(im, args.orientation, args.osd_min_confidence)
    )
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
    if color_only and not page["found"]:
        # No downstream correction is allowed without a page. Keep max_side/rotation.
        return im, None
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
    if pending_mask is not None:
        future, scale = pending_mask
        recovered = future.result()
        if recovered is not None:
            page["silhouette"] = ((recovered + 0.5) * scale - 0.5).tolist()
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
    if color_only:
        return im, None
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


def _as_rgb(image: np.ndarray) -> np.ndarray:
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("Expected an H x W x 3 RGB uint8 array")
    if min(image.shape[:2]) < 32:
        raise ValueError("Input shorter side must be >=32 pixels")
    return image


def page_summary(page: dict[str, Any]) -> dict[str, Any]:
    """Compact record of a page detection, small enough to log for every photo."""
    out = dict(
        found=bool(page["found"]), reason=page["reason"], score=round(float(page["score"]), 3)
    )
    if page["found"]:
        out["method"] = page["top_candidates"][0]["method"]
        out["corners"] = np.round(np.asarray(page["corners"], float), 1).tolist()
    return out


def _detect_rgb(image: np.ndarray, info: dict | None) -> dict[str, Any]:
    # Crop and homography consume corners only. GrabCut only updates the mask.
    page, _ = detect_page(cv2.cvtColor(image, cv2.COLOR_RGB2BGR), refine_silhouette=False)
    if info is not None:
        info["page"] = page_summary(page)
        if not page["found"]:
            info["skipped"] = page["reason"]
    return page


def crop_rgb(image: np.ndarray, info: dict | None = None) -> np.ndarray:
    """Crop-only control: the axis-aligned box around the accepted page corners.

    Same page detection as rectify_rgb, but no homography, so comparing the two
    separates the effect of geometry from the effect of zooming in on the page.
    """
    image = _as_rgb(image)
    page = _detect_rgb(image, info)
    if not page["found"]:
        return image
    q = np.asarray(page["corners"])
    h, w = image.shape[:2]
    x0, y0 = np.maximum(np.floor(q.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(q.max(axis=0)).astype(int) + 1, [w, h])
    if info is not None:
        info["crop_xyxy"] = [int(x0), int(y0), int(x1), int(y1)]
    return image[y0:y1, x0:x1].copy()


A4_RATIO = math.sqrt(2)


def rectify_rgb(image: np.ndarray, info: dict | None = None, aspect: str = "quad") -> np.ndarray:
    """Perspective correction only: warp the accepted page quadrilateral to a rectangle.

    aspect="quad": output sides follow the longer of each pair of opposite sides.
    aspect="a4":   output snaps to the A4 ratio (sqrt 2) when the measured quad is
                   plausibly a full sheet (long/short between 1.15 and 1.75);
                   other shapes (torn strips, screens) keep the quad aspect.
    No orientation, deskew, dewarp or photometric change is applied.
    """
    if aspect not in ("quad", "a4"):
        raise ValueError("aspect must be 'quad' or 'a4'")
    image = _as_rgb(image)
    page = _detect_rgb(image, info)
    if not page["found"]:
        return image
    q = order_quad(page["corners"])
    lengths = np.linalg.norm(q - np.roll(q, -1, axis=0), axis=1)
    w, h = max(lengths[0], lengths[2]), max(lengths[1], lengths[3])
    used = "quad"
    if aspect == "a4" and 1.15 <= max(w, h) / min(w, h) <= 1.75:
        long_side = max(w, h)
        w, h = (long_side, long_side / A4_RATIO) if w >= h else (long_side / A4_RATIO, long_side)
        used = "a4"
    w, h = max(2, round(w)), max(2, round(h))
    dst = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    matrix = cv2.getPerspectiveTransform(q, dst)
    out = cv2.warpPerspective(
        image, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
    if info is not None:
        info["aspect"] = used
        info["size_wh"] = [w, h]
    return out


def orient_rgb(
    image: np.ndarray, info: dict | None = None, *, orientation_mode: str = "geometry"
) -> np.ndarray:
    image = _as_rgb(image)
    if orientation_mode not in ("auto", "geometry"):
        raise ValueError("Unsupported orientation mode")
    result = reading_orientation(
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR), mode=orientation_mode
    )
    classical = result.get("classical", {})
    if info is not None:
        info["orientation"] = dict(
            clockwise=result["clockwise"],
            reason=result["reason"],
            method=result["method"],
            semantic_direction_resolved=result["semantic_direction_resolved"],
            cue=classical.get("cue"),
            vertical_axis=classical.get(
                "vertical_axis", result["axis"]["clockwise"] == 90
            ),
            direction_score=classical.get("direction_score", 0.0),
            punctuation=classical.get("punctuation", [0, 0]),
            bars=classical.get("bars"),
            axis_hint_used=classical.get("axis_hint_used", False),
        )
    if not result["clockwise"]:
        if info is not None:
            info["skipped"] = result["reason"]
        return image
    rotated, _ = quarter_turn(image, result["clockwise"])
    return rotated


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
    """The full scan pipeline on an RGB array, without files or VLM inference.

    Geometry (perspective, orientation, deskew, background, dewarp) followed by the
    conditional photometric steps (denoise, global exposure, sharpening).
    orientation="geometry" is purely classical; "auto" may call an installed
    Tesseract. No page and no accepted correction: the original pixels come back.
    `info` receives a compact summary; full_report=True stores the complete report.
    max_side=0 avoids an implicit resolution change in benchmark experiments.
    """
    image = _as_rgb(image)
    if orientation not in ("geometry", "auto", "osd", "off"):
        raise ValueError("Unsupported orientation mode")
    if rotate not in (None, 0, 90, 180, 270) or max_side < 0:
        raise ValueError("Invalid rotation or maximum side")
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    metrics = diagnostics(bgr) if full_report else dict(size_wh=[bgr.shape[1], bgr.shape[0]])
    report = dict(input_metrics=metrics, stages=[], warnings=[])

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
    with ThreadPoolExecutor(max_workers=1) as pool:
        corrected, _ = _pipeline_bgr(
            bgr, args, report, record, lambda *unused: None,
            mask_pool=None if full_report else pool,
        )
    if info is not None:
        info.update(report if full_report else _compact_scan_report(report))
        if not any(
            step["applied"] and step["name"] not in ("corners", "grayscale", "sauvola")
            for step in report["stages"]
        ):
            info["skipped"] = "No supported color correction; input pixels preserved"
    return cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)
