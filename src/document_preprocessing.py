#!/usr/bin/env python3
"""Classical document preprocessing with per-stage before/after illustrations.

Run from the repository root:
    python src/document_preprocessing.py --demo --input /path/to/WildDoc_preview
    python src/document_preprocessing.py --input docs/assets/preprocessing/inputs
    python src/document_preprocessing.py --self-test

The default geometry mode needs only NumPy, OpenCV and Pillow. Optional auto
orientation uses an already installed Tesseract; nothing is downloaded.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import textwrap
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = ROOT / "docs/assets/preprocessing/inputs"
DEFAULT_OUTPUT = ROOT / "results/preprocessing_preview"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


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


def save_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def read(path: Path) -> tuple[np.ndarray, int]:
    # EXIF is applied BEFORE corner detection. JSON coordinates refer to this raster.
    with Image.open(path) as src:
        if src.width * src.height > 45_000_000:
            raise ValueError("Input exceeds 45 megapixels")
        exif = int(src.getexif().get(274, 1))
        oriented = ImageOps.exif_transpose(src)
        if oriented.mode in ("RGBA", "LA") or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, "white")
            oriented = Image.alpha_composite(bg, rgba)
        im = cv2.cvtColor(np.asarray(oriented.convert("RGB")), cv2.COLOR_RGB2BGR)
    if min(im.shape[:2]) < 32:
        raise ValueError("Input shorter side must be >=32 pixels")
    return im, exif


def order_quad(points: np.ndarray) -> np.ndarray:
    q = np.asarray(points, np.float32).reshape(4, 2)
    c = q.mean(axis=0)
    q = q[np.argsort(np.arctan2(q[:, 1] - c[1], q[:, 0] - c[0]))]
    q = np.roll(q, -int(np.argmin(q.sum(axis=1))), axis=0)
    if (q[1, 0] - q[0, 0]) * (q[2, 1] - q[1, 1]) - (q[1, 1] - q[0, 1]) * (q[2, 0] - q[1, 0]) < 0:
        q = q[[0, 3, 2, 1]]
    return q.copy()


def detect_page(im: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
    """Multi-Canny + brightness/saturation contours. Scores are NOT probabilities.

    Four supported edges, inside/outside contrast and geometric validity are
    required. Distinct similar-scoring candidates cause abstention.
    """
    work = small(im, 1000)
    h, w = work.shape[:2]
    d = min(h, w)
    gray = cv2.cvtColor(work, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 1)
    edges = np.zeros_like(gray)
    sources = []
    kernel = np.ones((5, 5), np.uint8)
    for low, high in [(25, 75), (50, 150), (90, 220)]:
        e = cv2.Canny(blur, low, high)
        edges |= e
        sources.append((cv2.morphologyEx(e, cv2.MORPH_CLOSE, kernel), f"canny_{low}_{high}"))
    hsv = cv2.cvtColor(work, cv2.COLOR_BGR2HSV)
    otsu, _ = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    for threshold in [max(65.0, otsu * f) for f in (0.70, 0.80, 0.90, 1.0, 1.1)]:
        paper = ((gray > threshold) & (hsv[..., 1] < 65)).astype(np.uint8) * 255
        paper = cv2.morphologyEx(paper, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
        sources.append((paper, f"paper_{threshold:.1f}"))
    distance = cv2.distanceTransform((edges == 0).astype(np.uint8), cv2.DIST_L2, 3)
    candidates = []
    seen = set()
    for binary, method in sources:
        contours, _ = cv2.findContours(binary, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:25]:
            if cv2.contourArea(contour) < h * w * 0.15:
                continue
            for curve in [contour, cv2.convexHull(contour)]:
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
                        (cv2.convexHull(contour) if method.startswith("paper_") else contour)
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
                    support, contrast = [], []
                    center = q.mean(axis=0)
                    for a, b in zip(q, np.roll(q, -1, axis=0)):
                        xy = a + (b - a) * np.linspace(0.05, 0.95, 100)[:, None]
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
                        silhouette = np.zeros_like(gray)
                        cv2.drawContours(silhouette, [contour], -1, 255, cv2.FILLED)
                        inside = cv2.erode(silhouette, np.ones((11, 11), np.uint8))
                        outside = cv2.dilate(silhouette, np.ones((11, 11), np.uint8))
                        inner_ring = (silhouette > 0) & (inside == 0)
                        outer_ring = (outside > 0) & (silhouette == 0)
                        if inner_ring.sum() < 50 or outer_ring.sum() < 50:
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
                    score = (
                        0.48 * np.mean(support)
                        + 0.27 * np.clip(np.median(contrast) / 65, 0, 1)
                        + 0.25 * np.sqrt(area)
                        - 0.15 * border
                    )
                    seen.add(key)
                    candidates.append(
                        dict(
                            corners=q.tolist(),
                            score=float(score),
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
    ambiguous = bool(best and len(distinct) > 1 and best["score"] - distinct[1]["score"] < 0.035)
    found = bool(best and best["score"] >= 0.64 and not ambiguous)
    refinement = dict(applied=False, reason="no_accepted_page")
    if found:
        q = np.float32(best["corners"])
        if best["method"].startswith("paper_"):
            refinement = dict(applied=False, reason="curved_silhouette_corners_preserved")
        else:
            q, refinement = refine_boundary(q, edges)
        best["corners"] = q.tolist()
    if found:
        # Small color graph-cut recovers shadowed paper excluded by a brightness
        # threshold. The silhouette seeds the cut; no dataset-specific points.
        gc_image = small(work, 500)
        gh, gw = gc_image.shape[:2]
        scale_xy = np.array([gw / w, gh / h])
        seed = np.zeros((gh, gw), np.uint8)
        cv2.fillPoly(seed, [np.int32(np.array(best["silhouette"]) * scale_xy)], 255)
        hull = np.zeros_like(seed)
        cv2.fillConvexPoly(
            hull, cv2.convexHull(np.int32(np.array(best["silhouette"]) * scale_xy)), 255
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
                    best["silhouette"] = (
                        c.reshape(-1, 2)[:: max(1, len(c) // 800)] / scale_xy
                    ).tolist()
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


def text_evidence(im: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reject long rules and large chart fills before estimating text direction."""
    work = small(im, 1300)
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
    if axis["accepted"]:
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
    projection_angle, projection = projection_skew(gray)
    hough_angle, hough = estimate_skew(gray)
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


def estimate_background(luminance: np.ndarray) -> tuple[np.ndarray, int]:
    """Bounded-size morphological closing followed by median smoothing."""
    work = small(luminance, 600)
    kernel_size = max(15, (min(work.shape) // 18) | 1)
    background = cv2.morphologyEx(
        work,
        cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (kernel_size, kernel_size)),
    )
    background = cv2.medianBlur(background, 15)
    background = cv2.resize(
        background,
        (luminance.shape[1], luminance.shape[0]),
        interpolation=cv2.INTER_LINEAR,
    ).astype(np.float32)
    return background, kernel_size


def normalize_illumination(
    image: np.ndarray, valid: np.ndarray, background: np.ndarray, target: float
) -> np.ndarray:
    """Apply bounded Lab-L gain, protecting dark ink and saturated colors."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    lum = lab[..., 0].astype(np.float32)
    gain = np.clip(target / np.maximum(background, 32), 0.85, 1.7)
    ratio = lum / np.maximum(background, 32)
    saturation = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)[..., 1].astype(np.float32) / 255
    paper_weight = np.clip((ratio - 0.25) / 0.65, 0, 1) * (1 - 0.9 * saturation)
    corrected = u8(lum * (1 + (gain - 1) * paper_weight))
    lab[..., 0][valid] = corrected[valid]
    result = cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)
    result[~valid] = image[~valid]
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


STAGE_TITLES = {
    "input_exif": "Input and EXIF orientation",
    "dewarp": "Curved boundary flattening",
    "background": "Remove surroundings outside paper",
    "corners": "Document corners and boundary verification",
    "perspective": "Perspective rectification from the four corners",
    "orientation": "Rotation into reading orientation",
    "deskew": "Residual text-line deskew",
    "denoise": "Edge-preserving denoising",
    "illumination": "Shadow and illumination correction",
    "tone": "Brightness or local contrast adjustment",
    "sharpen": "Conservative sharpening",
    "grayscale": "Text branch: grayscale conversion",
    "sauvola": "Text branch: Sauvola binarization",
}


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def rgb_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray(
        cv2.cvtColor(array, cv2.COLOR_BGR2RGB) if array.ndim == 3 else array
    ).convert("RGB")


def before_after(
    before: np.ndarray, after: np.ndarray, title: str, detail: str, status: str
) -> Image.Image:
    """Same-size panels preserve aspect ratio; original dimensions are displayed."""
    canvas = Image.new("RGB", (1440, 590), "#eef2f6")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 15), title, font=font(25), fill="#162b42")
    draw.text((24, 53), status, font=font(18), fill="#225b76")
    for i, (label, array) in enumerate([("BEFORE", before), ("AFTER", after)]):
        x = 24 + i * 716
        draw.rounded_rectangle((x, 85, x + 692, 510), radius=8, fill="white")
        draw.text(
            (x + 14, 94),
            f"{label}  |  {array.shape[1]} × {array.shape[0]} px",
            font=font(19),
            fill="#283d50",
        )
        panel = rgb_image(array)
        panel.thumbnail((660, 365), Image.Resampling.LANCZOS)
        canvas.paste(panel, (x + 346 - panel.width // 2, 133 + (365 - panel.height) // 2))
    for j, line in enumerate(textwrap.wrap(detail, width=133)[:2]):
        draw.text((24, 528 + j * 24), line, font=font(18), fill="#3c4c5e")
    return canvas


def overview(folder: Path, steps: list[dict[str, Any]], input_name: str) -> None:
    width, row_height = 1440, 590
    canvas = Image.new("RGB", (width, 110 + row_height * len(steps)), "#dce4ed")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 16),
        "DOCUMENT PREPROCESSING — BEFORE / AFTER AT EVERY STEP",
        font=font(28),
        fill="#162b42",
    )
    draw.text((24, 63), input_name[:110], font=font(18), fill="#3c4c5e")
    for i, step in enumerate(steps):
        with Image.open(folder / step["comparison_file"]) as panel:
            panel = panel.resize((1440, row_height), Image.Resampling.LANCZOS)
            canvas.paste(panel, (0, 110 + i * row_height))
    canvas.save(folder / "all_steps.jpg", quality=92, subsampling=0)


def _pipeline_bgr(
    im: np.ndarray,
    args: SimpleNamespace,
    report: dict,
    stage: Callable,
    artifact: Callable,
) -> tuple[np.ndarray, np.ndarray]:
    """One shared execution path for the file CLI and the RGB evaluation API."""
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
    angle, skew = robust_skew(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))
    if angle and page["found"]:
        im, rotation = rotate_expand(im, angle)
        matrix = rotation @ matrix
    stage(
        "deskew",
        im,
        bool(angle and page["found"]),
        "Text projection plus Hough after perspective; verified page required",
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
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lum = lab[..., 0]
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
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lum = lab[..., 0]
    # Background estimation on bounded grid: closing removes dark foreground;
    # median suppresses residual texture. Bounded gain avoids destructive whitening.
    background, ksize = estimate_background(lum)
    artifact("illumination_background.png", u8(background))
    bg_values = background[valid]
    spread = float(np.percentile(bg_values, 90) - np.percentile(bg_values, 10))
    target = float(np.percentile(bg_values, 90))
    illumination = page["found"] and spread > 22 and target > 70
    if illumination:
        im = normalize_illumination(im, valid, background, target)
    stage(
        "illumination",
        im,
        illumination,
        "Close/median background division on Lab-L; bounded gain",
        background_spread=spread,
        target=target,
        gain_bounds=[0.85, 1.7],
        work_side=600,
        kernel=ksize,
        foreground_protection="relative_luminance_and_saturation",
        description=f"Estimated background spread={spread:.1f}. Bounded illumination gain is applied when needed, with protection for colored fills.",
    )
    lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB)
    lum = lab[..., 0]
    p5, p95 = np.percentile(lum[valid], [5, 95])
    gamma = 1.0
    contrast = False
    # Select ONE tonal operation, rather than stacking Retinex/gamma/CLAHE.
    if page["found"] and not illumination:
        median_bg = float(np.median(bg_values))
        if median_bg < 145 and median_bg > 20:
            gamma = float(np.clip(np.log(0.75) / np.log(median_bg / 255.0), 0.65, 1.0))
        elif p95 - p5 < 100 and p95 - p5 > 15:
            contrast = True
        if gamma != 1.0 or contrast:
            im = adjust_tone(im, valid, gamma=gamma, clahe=contrast)
    stage(
        "tone",
        im,
        gamma != 1.0 or contrast,
        "One of gamma/CLAHE; skipped after illumination correction",
        gamma=gamma,
        clahe=contrast,
        description=f"Gamma={gamma:.3f}; CLAHE={'yes' if contrast else 'no'}. Tone adjustment is not stacked after illumination correction.",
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


def preprocess_rgb(
    image: np.ndarray,
    info: dict | None = None,
    *,
    orientation: str = "geometry",
    max_side: int = 0,
    rotate: int | None = None,
    osd_min_confidence: float = 15.0,
) -> np.ndarray:
    """Return a color RGB scan without files, OCR downloads or VLM inference.

    No page and no accepted orientation correction: return the original pixels.
    Geometry mode reports ambiguous 90/270 candidates rather than guessing.
    max_side=0 avoids an implicit resolution change in benchmark experiments.
    """
    if (
        not isinstance(image, np.ndarray)
        or image.dtype != np.uint8
        or image.ndim != 3
        or image.shape[2] != 3
    ):
        raise ValueError("Expected an H x W x 3 RGB uint8 array")
    if min(image.shape[:2]) < 32:
        raise ValueError("Input shorter side must be >=32 pixels")
    if orientation not in ("geometry", "auto", "osd", "off"):
        raise ValueError("Unsupported orientation mode")
    if rotate not in (None, 0, 90, 180, 270) or max_side < 0:
        raise ValueError("Invalid rotation or maximum side")
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    report = dict(input_metrics=diagnostics(bgr), stages=[], warnings=[])

    def record(
        name,
        output,
        applied=True,
        reason="",
        visualization=False,
        description="",
        **parameters,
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
        info.update(report)
        if not any(
            step["applied"] and step["name"] not in ("grayscale", "sauvola")
            for step in report["stages"]
        ):
            info["skipped"] = "No supported color correction; input pixels preserved"
    return cv2.cvtColor(corrected, cv2.COLOR_BGR2RGB)


def crop_rgb(image: np.ndarray, info: dict | None = None) -> np.ndarray:
    """Crop-only control using the same accepted page proposal as the scan."""
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] != 3:
        raise ValueError("Expected an H x W x 3 RGB uint8 array")
    page, _ = detect_page(cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if info is not None:
        info["page_detection"] = page
    if not page["found"]:
        if info is not None:
            info["skipped"] = page["reason"]
        return image
    q = np.asarray(page["corners"])
    h, w = image.shape[:2]
    x0, y0 = np.maximum(np.floor(q.min(axis=0)).astype(int), 0)
    x1, y1 = np.minimum(np.ceil(q.max(axis=0)).astype(int) + 1, [w, h])
    if info is not None:
        info["crop_xyxy"] = [int(x0), int(y0), int(x1), int(y1)]
    return image[y0:y1, x0:x1].copy()


def process(path: Path, folder: Path, args: SimpleNamespace) -> dict[str, Any]:
    start = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    im, exif = read(path)
    initial = diagnostics(im)
    report = dict(
        input=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        exif_orientation=exif,
        input_metrics=initial,
        stages=[],
        warnings=[],
    )
    steps = report["stages"]
    with Image.open(path) as raw:
        previous = cv2.cvtColor(np.asarray(raw.convert("RGB")), cv2.COLOR_RGB2BGR)

    def stage(
        name,
        image,
        applied=True,
        reason="",
        visualization=False,
        description="",
        **params,
    ):
        nonlocal previous
        filename = f"{len(steps):02d}_{name}.png"
        comparison_file = f"before_after/{len(steps):02d}_{name}.jpg"
        write(folder / filename, image)
        title = f"{len(steps):02d}. {STAGE_TITLES[name]}"
        status = (
            "ANNOTATION ONLY"
            if visualization
            else "APPLIED"
            if applied
            else "SKIPPED / NO CHANGE NEEDED"
        )
        panel = before_after(previous, image, title, description or reason, status)
        (folder / "before_after").mkdir(exist_ok=True)
        panel.save(folder / comparison_file, quality=91, subsampling=0)
        steps.append(
            dict(
                name=name,
                title=STAGE_TITLES[name],
                file=filename,
                comparison_file=comparison_file,
                applied=bool(applied),
                visualization=visualization,
                reason=reason,
                description=description,
                parameters=params,
                input_size_wh=[previous.shape[1], previous.shape[0]],
                size_wh=[image.shape[1], image.shape[0]],
            )
        )
        if not visualization:
            previous = image.copy()

    stage(
        "input_exif",
        im,
        exif != 1,
        "EXIF orientation applied before analysis",
        description=f"EXIF orientation: {exif}. Subsequent corner coordinates refer to the oriented raster.",
    )
    im, binary = _pipeline_bgr(
        im, args, report, stage, lambda name, image: write(folder / name, image)
    )
    overview(folder, steps, path.name)
    report["seconds"] = time.perf_counter() - start
    report["status"] = (
        "processed"
        if report["page_detection"]["found"]
        and report["reading_orientation"]["semantic_direction_resolved"]
        else "review_required"
    )
    # Small 3-panel contact sheet; original / corrected color / binary.
    canvas = np.full((320, 3 * 300, 3), 240, np.uint8)
    original, _ = read(path)
    for i, (label, panel) in enumerate(
        [
            ("INPUT", original),
            ("COLOR", im),
            ("BINARY", cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)),
        ]
    ):
        panel = small(panel, 280)
        ph, pw = panel.shape[:2]
        canvas[30 : 30 + ph, i * 300 : i * 300 + pw] = panel
        cv2.putText(canvas, label, (i * 300 + 5, 22), 0, 0.6, (0, 0, 0), 1)
    write(folder / "comparison.png", canvas)
    save_json(folder / "report.json", report)
    return report


def prepare_samples(source: Path, target: Path) -> None:
    files = sorted(p for p in source.iterdir() if p.suffix.lower() in EXTENSIONS and p.is_file())
    if len(files) < 100:
        raise ValueError(f"100 samples required, found {len(files)}")
    if any(target.iterdir()):
        raise ValueError("Sample destination must be empty to avoid mixing selections")
    # Existing 100-image set is preserved; larger sets use seeded sampling.
    if len(files) > 100:
        rng = np.random.default_rng(20261115)
        files = [files[i] for i in sorted(rng.choice(len(files), 100, replace=False).tolist())]
    manifest = []
    for p in files:
        dest = target / p.name
        shutil.copy2(p, dest)
        manifest.append(
            dict(
                source=p.name,
                file=p.name,
                sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
            )
        )
    save_json(target / "manifest.json", manifest)
    print(f"Copied {len(files)} samples to {target}")


def create_demo_page() -> np.ndarray:
    """An original procedural chart-and-table page; no dataset material."""
    page = np.full((900, 650, 3), 245, np.uint8)
    cv2.putText(page, "DOCUMENT SCAN EXAMPLE", (38, 58), 0, 0.85, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(
        page,
        "Classical geometry and document preprocessing",
        (38, 92),
        0,
        0.53,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    for i, value in enumerate([42, 67, 51, 83, 60, 74]):
        x = 76 + i * 84
        top = 390 - value * 3
        cv2.rectangle(page, (x, top), (x + 43, 390), (155, 100 + i * 9, 30), -1)
        cv2.putText(page, str(value), (x + 2, top - 12), 0, 0.52, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(page, str(2021 + i), (x - 3, 418), 0, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.line(page, (56, 390), (602, 390), (70, 70, 70), 1)
    cv2.putText(
        page,
        "Yearly measurements (illustrative values)",
        (38, 460),
        0,
        0.57,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )
    for i, line in enumerate(
        [
            "A straight page supports reliable reading.",
            "Preserve the chart colors and numerical labels.",
            "Apply only the corrections supported by evidence.",
            "Keep uncertain geometry available for review.",
        ]
    ):
        cv2.putText(page, line, (38, 505 + i * 33), 0, 0.57, (40, 40, 40), 1, cv2.LINE_AA)
    for y in range(670, 832, 40):
        cv2.line(page, (38, y), (610, y), (100, 100, 100), 1)
    for x in [38, 220, 420, 610]:
        cv2.line(page, (x, 670), (x, 830), (100, 100, 100), 1)
    for j, line in enumerate(
        [
            "Item          Value          Status",
            "Sample A      42.50          Ready",
            "Sample B      67.25          Ready",
            "Sample C      51.75          Ready",
        ]
    ):
        cv2.putText(page, line, (48, 697 + j * 40), 0, 0.50, (35, 35, 35), 1, cv2.LINE_AA)
    return page


def generate_examples(
    output: Path, *, assets: Path | None = None, source: Path, orientation: str = "auto"
) -> dict:
    """Publish the ten real WildDoc preview photos and their actual pipeline steps.

    Full-resolution processing stays in output; only downscaled documentation
    previews and execution metadata are published. No rotation hints are used.
    """
    paths = [p for p in source.iterdir() if p.is_file() and p.suffix.lower() in EXTENSIONS]
    expected = {f"ChartQA-test_human-1-{i}.jpg" for i in range(0, 20, 2)}
    if len(paths) != 10 or {p.name for p in paths} != expected:
        raise ValueError("Expected the ten ChartQA-test_human-1-{0,2,...,18}.jpg preview photos")
    paths.sort(key=lambda p: int(p.stem.rsplit("-", 1)[-1]))
    target = assets if assets is not None else output / "illustrations"
    if source.resolve() == target.resolve():
        raise ValueError("The documentation destination must differ from the source directory")
    output.mkdir(parents=True, exist_ok=True)
    (target / "inputs").mkdir(parents=True, exist_ok=True)
    options = SimpleNamespace(
        max_side=2200, rotate=None, orientation=orientation, osd_min_confidence=15.0
    )
    cases = []
    source_is_bundled = source.resolve() == (target / "inputs").resolve()

    def sanitize(value):
        if isinstance(value, dict):
            return {key: sanitize(item) for key, item in value.items() if key != "diagnostic"}
        if isinstance(value, list):
            return [sanitize(item) for item in value]
        return value

    def jpeg_preview(source_file, destination, max_side=1200):
        with Image.open(source_file) as image:
            image = image.convert("RGB")
            image.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
            image.save(destination, quality=90, subsampling=0)

    for number, path in enumerate(paths, 1):
        private = output / path.stem
        public = target / "cases" / path.stem
        (public / "steps").mkdir(parents=True, exist_ok=True)
        for old_step in (public / "steps").glob("[0-9][0-9]_*.jpg"):
            old_step.unlink()
        report = process(path, private, options)
        input_preview = target / "inputs" / path.name
        if path.resolve() != input_preview.resolve():
            oriented, _ = read(path)
            rgb_image(small(oriented, 1200)).save(input_preview, quality=92, subsampling=0)
        original_chart = (
            "Pew Research Center"
            if int(path.stem.rsplit("-", 1)[-1]) in (4, 6, 8, 12, 14)
            else "Our World in Data"
        )
        credit = f"Photo: WildDoc (ByteDance, academic use). Original chart: {original_chart}, via ChartQA."
        applied = [step["name"] for step in report["stages"] if step["applied"]]
        preview_steps = []
        for step in report["stages"]:
            relative = Path("steps") / (Path(step["comparison_file"]).stem + ".jpg")
            jpeg_preview(private / step["comparison_file"], public / relative)
            preview_steps.append(
                {
                    "name": step["name"],
                    "title": step["title"],
                    "applied": step["applied"],
                    "visualization": step["visualization"],
                    "reason": step["reason"],
                    "description": step["description"],
                    "parameters": sanitize(step["parameters"]),
                    "input_size_wh": step["input_size_wh"],
                    "output_size_wh": step["size_wh"],
                    "comparison_file": relative.as_posix(),
                }
            )
        jpeg_preview(private / "all_steps.jpg", public / "all_steps.jpg", 6600)
        # Reduce the complete panel uniformly to 1080 pixels wide, retaining all rows.
        with Image.open(public / "all_steps.jpg") as image:
            image = image.resize(
                (1080, round(image.height * 1080 / image.width)), Image.Resampling.LANCZOS
            )
            image.save(public / "all_steps.jpg", quality=88, subsampling=0)
        jpeg_preview(private / "final_color.png", public / "final_color.jpg")
        with Image.open(private / "final_binary.png") as image:
            image.thumbnail((1200, 1200), Image.Resampling.NEAREST)
            image.save(public / "final_binary.png", optimize=True)
        before, _ = read(path)
        after = cv2.imread(str(private / "final_color.png"))
        page = report["page_detection"]
        direction = report["reading_orientation"]
        details = (
            f"Perspective: {'applied' if page['found'] else 'skipped; boundary unverified'}. "
            f"Reading rotation: {direction['clockwise']} degrees. "
            f"Direction evidence: {'accepted' if direction['semantic_direction_resolved'] else 'unresolved'}. "
            "Boundary flattening is conditional; internal creases may remain."
        )
        panel = before_after(
            before, after, f"Test {number:02d}: {path.stem}", details, "ACTUAL PHONE-PHOTO RESULT"
        )
        panel.thumbnail((1200, 492), Image.Resampling.LANCZOS)
        panel.save(public / "comparison.jpg", quality=92, subsampling=0)
        public_report = {
            "image": path.name,
            "source_sha256": report["sha256"],
            "input_metrics": report["input_metrics"],
            "output_metrics": report["output_metrics"],
            "page_detection": page,
            "reading_orientation": sanitize(direction),
            "input_to_output_matrix": report["input_to_output_matrix"],
            "boundary_dewarp": report["boundary_dewarp"],
            "stages": preview_steps,
            "warnings": report["warnings"],
            "skipped_unsafe_operations": report["skipped_unsafe_operations"],
            "status": report["status"],
            "credit": credit,
            "note": "Documentation previews are downscaled. Decisions and pixel dimensions refer to the processed source raster.",
        }
        save_json(public / "report.json", public_report)
        lines = [
            f"# Test {number:02d}: {path.stem}",
            "",
            credit,
            "",
            f"Perspective: **{'applied' if page['found'] else 'skipped — boundary unverified'}**. "
            f"Clockwise reading rotation: **{direction['clockwise']} degrees**. "
            f"Reading-direction evidence: **{'accepted' if direction['semantic_direction_resolved'] else 'unresolved'}**.",
            "",
            f"![Original phone-photo preview](../../inputs/{path.name})",
            "",
            "## Input and final color result",
            "",
            "![Input and final color result](comparison.jpg)",
            "",
            "## Each preprocessing step",
            "",
            "Every pair shows the actual input and output of that stage. Skipped corrections are identified explicitly; a configured size limit may still resize an unverified input. No filter is forced for illustration.",
            "",
        ]
        for step in preview_steps:
            state = (
                "annotation only"
                if step["visualization"]
                else "applied"
                if step["applied"]
                else "skipped / no change needed"
            )
            lines += [
                f"### {step['title']} — {state}",
                "",
                step["description"] or step["reason"],
                "",
                f"![{step['title']}: before and after]({step['comparison_file']})",
                "",
            ]
        lines += [
            "## Complete workflow",
            "",
            "![All processing steps](all_steps.jpg)",
            "",
            "## Final scan-style outputs",
            "",
            "![Final color scan](final_color.jpg)",
            "",
            "[Binary text output](final_binary.png) · [Execution record](report.json)",
            "",
            "The color result retains chart fills. The binary output is a separate text branch. "
            "A single homography does not flatten folds; these outputs are not Adobe Scan results.",
            "",
        ]
        (public / "README.md").write_text("\n".join(lines), encoding="utf-8")
        cases.append(
            {
                "image": path.name,
                "source_sha256": report["sha256"],
                "input_preview": f"inputs/{path.name}",
                "preview_sha256": hashlib.sha256(input_preview.read_bytes()).hexdigest(),
                "source_size_wh": report["input_metrics"]["size_wh"],
                "case_directory": f"cases/{path.stem}",
                "page_accepted": page["found"],
                "clockwise_rotation": direction["clockwise"],
                "reading_direction_resolved": direction["semantic_direction_resolved"],
                "status": report["status"],
                "applied_stages": applied,
                "credit": credit,
            }
        )
        print(
            f"[{number}/10] {path.name}: perspective={page['found']}, rotation={direction['clockwise']}",
            flush=True,
        )
    summary = {
        "images": 10,
        "page_accepted": sum(c["page_accepted"] for c in cases),
        "reading_direction_resolved": sum(c["reading_direction_resolved"] for c in cases),
        "orientation_rotated": sum(c["clockwise_rotation"] != 0 for c in cases),
        "before_after_pairs": sum(
            len(list((target / c["case_directory"] / "steps").glob("*.jpg"))) for c in cases
        ),
    }
    manifest = {
        "test_set": "WildDoc_preview — ten real phone photographs",
        "source_family": "WildDoc / ChartQA",
        "source_resolution": "bundled downscaled previews"
        if source_is_bundled
        else "provided original-resolution photos",
        "implementation": {
            "file": "src/document_preprocessing.py",
            "sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        },
        "settings": {
            "orientation": orientation,
            "rotation_hints": None,
            "max_processing_side": 2200,
            "max_published_photo_side": 1200,
            "before_after_width": 1200,
            "all_steps_width": 1080,
        },
        "versions": {
            "python": platform.python_version(),
            "opencv": cv2.__version__,
            "numpy": np.__version__,
        },
        "summary": summary,
        "cases": cases,
        "limitations": "Visual test set, not a labeled accuracy benchmark. Accepted decisions are not proof of correctness. No Qwen or Adobe Scan comparison was run.",
    }
    save_json(target / "manifest.json", manifest)
    with (target / "test_set.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "image",
            "source_sha256",
            "source_size_wh",
            "page_accepted",
            "clockwise_rotation",
            "reading_direction_resolved",
            "status",
            "credit",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows({key: case[key] for key in fields} for case in cases)
    lines = [
        "# WildDoc preview: ten real phone-photo tests",
        "",
        "These are the ten real photos supplied in `WildDoc-Datasets/WildDoc_preview`. "
        "Each case includes the input preview, actual per-stage before/after views, the complete workflow, final color/binary outputs and an execution record.",
        "",
        "Original-resolution processing runs locally. Committed images are downscaled documentation previews. "
        "No synthetic images or manual rotation hints are used in this gallery.",
        "",
        "| Test image | Perspective | Reading rotation | Review |",
        "|---|---|---|---|",
    ]
    for case in cases:
        lines.append(
            f"| [{case['image']}]({case['case_directory']}/README.md) | "
            f"{'Applied' if case['page_accepted'] else 'Skipped'} | {case['clockwise_rotation']}° | "
            f"{'Required' if case['status'] == 'review_required' else 'Inspect result'} |"
        )
    for number, case in enumerate(cases, 1):
        lines += [
            "",
            f"## {number:02d}. {case['image']}",
            "",
            case["credit"],
            "",
            f"![Input and preprocessing result]({case['case_directory']}/comparison.jpg)",
            "",
            f"[Each step]({case['case_directory']}/README.md) · [All steps in one image]({case['case_directory']}/all_steps.jpg) · "
            f"[Color scan]({case['case_directory']}/final_color.jpg) · [Binary output]({case['case_directory']}/final_binary.png)",
        ]
    lines += [
        "",
        "A skipped stage is reported explicitly. Curved paper, clipped text and unverified boundaries can remain; "
        "a processed image is not a claim of perfect rectification or measured model improvement.",
        "",
    ]
    (target / "README.md").write_text("\n".join(lines), encoding="utf-8")
    return manifest


def self_test(output: Path = DEFAULT_OUTPUT) -> int:
    """Known geometry, threshold math, skew sign, safe rejection; no real-label leakage."""
    results = []

    def check(name, passed, **data):
        results.append(dict(test=name, passed=bool(passed), **data))

    q = np.float32([[70, 80], [520, 45], [550, 650], [50, 670]])
    for perm in [q, q[[2, 0, 3, 1]], q[::-1]]:
        check("corner_order", np.allclose(order_quad(perm), q))
    page = np.full((600, 450, 3), 235, np.uint8)
    for y in range(55, 550, 28):
        cv2.putText(page, "Document 123.45 test", (25, y), 0, 0.55, (25, 25, 25), 1)
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [449, 0], [449, 599], [0, 599]]), q)
    photo = cv2.warpPerspective(page, m, (620, 730), borderValue=(45, 60, 70))
    det, _ = detect_page(photo)
    err = (
        float(np.mean(np.linalg.norm(np.array(det["corners"]) - q, axis=1)))
        if det["found"]
        else 999.0
    )
    check("synthetic_corner_detection", det["found"] and err < 8, mean_corner_error_px=err)
    if det["found"]:
        rectified, matrix = perspective(photo, det["corners"], 1600)
        mapped = cv2.perspectiveTransform(np.float32(det["corners"]).reshape(1, 4, 2), matrix)[0]
        expected = np.float32(
            [
                [0, 0],
                [rectified.shape[1] - 1, 0],
                [rectified.shape[1] - 1, rectified.shape[0] - 1],
                [0, rectified.shape[0] - 1],
            ]
        )
        check("homography_mapping", np.max(np.abs(mapped - expected)) < 0.01)
    for val in [0, 127, 255]:
        b, _ = sauvola(np.full((64, 80), val, np.uint8), 25)
        check(f"sauvola_constant_{val}", np.all(b == (0 if val == 0 else 255)))
    rng = np.random.default_rng(7)
    g = rng.integers(0, 256, (37, 43), dtype=np.uint8)
    b, _ = sauvola(g, 9)
    # Independent direct local-window moments at interior pixels.
    passed = True
    for y, x in [(10, 10), (20, 30), (12, 17)]:
        block = g[y - 4 : y + 5, x - 4 : x + 5].astype(float)
        t = block.mean() * (1 + 0.2 * (block.std() / 128 - 1))
        passed &= b[y, x] == (255 if g[y, x] > t else 0)
    check("sauvola_direct_formula", passed)
    ruled = page.copy()
    for y in range(70, 560, 40):
        cv2.line(ruled, (25, y), (425, y), (40, 40, 40), 1)
    for angle in [-4.0, 4.0]:
        tilted, _ = rotate_expand(ruled, angle)
        correction, info = estimate_skew(cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY))
        check(f"deskew_sign_{angle}", abs(correction + angle) < 1, estimated=correction)
    blank, _ = detect_page(np.full((400, 300, 3), 255, np.uint8))
    check("blank_abstention", not blank["found"])
    sample = np.arange(7 * 11, dtype=np.uint8).reshape(7, 11)
    for turn in [0, 90, 180, 270]:
        rotated, transform = quarter_turn(sample, turn)
        ok = True
        for y, x in [(0, 0), (6, 10), (2, 8)]:
            xx, yy, _ = np.rint(transform @ np.array([x, y, 1])).astype(int)
            ok &= rotated[yy, xx] == sample[y, x]
        check(f"quarter_turn_matrix_{turn}", ok)
    check(
        "osd_output_parsing",
        parse_osd(
            "Orientation in degrees: 90\nRotate: 270\nOrientation confidence: 22.5\nScript: Latin\n"
        )
        == dict(clockwise=270, confidence=22.5, script="Latin"),
    )
    check("osd_invalid_output", parse_osd("Too few characters") is None)
    text_page = np.full((900, 650, 3), 255, np.uint8)
    for y in range(45, 860, 33):
        cv2.putText(
            text_page,
            "This is a sample document line of text.",
            (25, y),
            0,
            0.65,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    for turn in [0, 90]:
        rotated, _ = quarter_turn(text_page, turn)
        evidence = axis_orientation(rotated)
        check(f"text_axis_{turn}", evidence["accepted"] == bool(turn), estimate=evidence)
    for angle in [-3.7, 3.7]:
        tilted, _ = rotate_expand(text_page, angle)
        correction, info = robust_skew(cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY))
        check(
            f"projection_skew_{angle}",
            abs(correction + angle) < 0.35,
            estimated=correction,
        )
    header = "level\tconf\ttext\n"
    meaningful = score_ocr_tsv(header + "5\t90\tdocument\n5\t95\t2026\n")
    junk = score_ocr_tsv(header + "5\t95\t|\n5\t99\t6\n5\t20\twrong\n")
    check(
        "readability_tokens",
        meaningful["tokens"] == 2
        and meaningful["alpha_chars"] == 8
        and meaningful["numeric_chars"] == 4,
    )
    check("readability_reject_symbols_single_digits", junk["score"] == 0)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "self_test.json", results)
    print(json.dumps(results, indent=2))
    return 0 if all(r["passed"] for r in results) else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--prepare-samples", type=Path)
    parser.add_argument("--limit", type=int, default=100)
    parser.add_argument("--max-side", type=int, default=2200)
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=None,
        help="Override automatic reading direction; clockwise after perspective, all inputs",
    )
    parser.add_argument(
        "--orientation", choices=["auto", "geometry", "osd", "off"], default="geometry"
    )
    parser.add_argument("--osd-min-confidence", type=float, default=15.0)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Build the real ten-photo test gallery; requires --input",
    )
    parser.add_argument(
        "--assets",
        type=Path,
        help="Destination for downscaled real-photo test illustrations",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    if args.self_test:
        return self_test(args.output)
    if args.demo:
        if args.input is None:
            parser.error("--demo requires --input pointing to WildDoc_preview")
        generate_examples(
            args.output, assets=args.assets, source=args.input, orientation=args.orientation
        )
        return 0
    if args.input is None:
        args.input = DEFAULT_INPUT
    if args.limit < 1 or not 256 <= args.max_side <= 5000:
        parser.error("--limit >=1 and 256 <= --max-side <=5000 required")
    args.input.mkdir(parents=True, exist_ok=True)
    if args.prepare_samples:
        prepare_samples(args.prepare_samples, args.input)
        return 0
    if (
        args.input.resolve() == args.output.resolve()
        or args.input.resolve() in args.output.resolve().parents
    ):
        parser.error("Output must be outside input")
    paths = sorted(
        p for p in args.input.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file()
    )[: args.limit]
    if not paths:
        parser.error("No images found; use --prepare-samples first")
    args.output.mkdir(parents=True, exist_ok=True)
    run_start = time.perf_counter()
    rows, cards = [], []
    for i, path in enumerate(paths, 1):
        rel = path.relative_to(args.input).as_posix()
        ident = f"{i:03d}_{hashlib.sha256(rel.encode()).hexdigest()[:12]}"
        folder = args.output / ident
        try:
            report = process(path, folder, args)
            row = dict(
                image=rel,
                folder=ident,
                status=report["status"],
                page_found=report["page_detection"]["found"],
                page_score=report["page_detection"]["score"],
                clockwise=report["reading_orientation"]["clockwise"],
                orientation_method=report["reading_orientation"]["method"],
                reading_direction_resolved=report["reading_orientation"][
                    "semantic_direction_resolved"
                ],
                seconds=report["seconds"],
                error="",
            )
            links = "".join(
                f'<details><summary>{html.escape(s["title"])}</summary><img loading="lazy" src="{ident}/{s["comparison_file"]}"><p>{html.escape(s["description"] or s["reason"])}</p><a href="{ident}/{s["file"]}">Full-resolution stage</a></details>'
                for s in report["stages"]
            )
            cards.append(
                f'<article><h2>{i}: {html.escape(rel)}</h2><p>{row["status"]} | score {row["page_score"]:.3f} | {row["seconds"]:.2f}s</p><img loading="lazy" src="{ident}/comparison.png"><p><a href="{ident}/all_steps.jpg">All steps in one image</a> · Rotation: {row["clockwise"]}° ({html.escape(row["orientation_method"])})</p>{links}<a href="{ident}/report.json">JSON</a> · <a href="{ident}/final_color.png">Color</a> · <a href="{ident}/final_binary.png">Binary</a></article>'
            )
        except Exception as e:
            row = dict(
                image=rel,
                folder=ident,
                status="error",
                page_found=False,
                page_score=0.0,
                clockwise=0,
                orientation_method="error",
                reading_direction_resolved=False,
                seconds=0.0,
                error=f"{type(e).__name__}: {e}",
            )
            folder.mkdir(parents=True, exist_ok=True)
            save_json(folder / "error.json", row)
            cards.append(
                f"<article><h2>{html.escape(rel)}</h2><p>{html.escape(row['error'])}</p></article>"
            )
        rows.append(row)
        print(
            f"[{i}/{len(paths)}] {row['status']}: {rel[:32]} ({row['seconds']:.2f}s)",
            flush=True,
        )
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    elapsed = time.perf_counter() - run_start
    summary = dict(
        images=len(rows),
        processed=sum(r["status"] != "error" for r in rows),
        page_accepted=sum(r["page_found"] for r in rows),
        review_required=sum(r["status"] == "review_required" for r in rows),
        errors=sum(r["status"] == "error" for r in rows),
        orientation_rotated=sum(r["clockwise"] != 0 for r in rows),
        reading_direction_resolved=sum(r["reading_direction_resolved"] for r in rows),
        elapsed_seconds=elapsed,
        mean_seconds=elapsed / len(rows),
        versions=dict(
            python=platform.python_version(),
            opencv=cv2.__version__,
            numpy=np.__version__,
        ),
        settings=dict(
            max_side=args.max_side,
            rotate=args.rotate,
            orientation=args.orientation,
            osd_min_confidence=args.osd_min_confidence,
            tesseract=shutil.which("tesseract"),
            opencv_threads=1,
        ),
        accuracy="Unknown: accepted-page count is coverage, not detection accuracy; no real corner labels used.",
    )
    save_json(args.output / "run_summary.json", summary)
    save_json(
        args.output / "run_manifest.json",
        dict(
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            inputs=rows,
        ),
    )
    doc = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Document preprocessing</title><style>body{font:15px system-ui;margin:25px;background:#eee}article{padding:20px;margin:20px 0;background:white}img{max-width:100%;height:auto}details{margin:12px 0;border:1px solid #ddd;padding:10px}summary{cursor:pointer}a{display:inline-block;margin:4px}h2{overflow-wrap:anywhere}</style><h1>Document preprocessing: illustrated results</h1><p>Each document includes a complete workflow image and expandable before/after views. Green corners are accepted; orange proposals are not applied. Acceptance is coverage, not measured accuracy. Curved pages and uncertain reading directions require review.</p><pre>'
        + html.escape(json.dumps(summary, ensure_ascii=False, indent=2))
        + "</pre>"
        + "".join(cards)
        + "</html>"
    )
    (args.output / "index.html").write_text(doc, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
