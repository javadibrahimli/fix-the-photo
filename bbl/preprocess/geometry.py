from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from .imaging import as_rgb, order_quad, small
from .orientation.evidence import text_evidence


# candidate quads are ranked by a weighted feature sum; tuned on hand-labelled corners outside WildDoc (eval_corners.py)
PAGE_SCORE_WEIGHTS = dict(support=0.48, contrast=0.27, area=0.25, border=-0.15, paper=0.0)
PAGE_ACCEPT_SCORE = 0.64
PAGE_AMBIGUITY_MARGIN = 0.035
PAGE_BORDER_VETO_THRESHOLD = 0.25
PAGE_BOUNDARY_TEXT_THRESHOLD = 0.03
PAGE_MIN_PAPER_TRANSITION = 0.075
CANDIDATE_LOG: list | None = None  # set to [] to record every candidate (tuning only)


def _boundary_text_conflict(
    q: np.ndarray, text_mask: np.ndarray, paper_like: np.ndarray, d: int
) -> bool:
    h, w = paper_like.shape
    center = q.mean(axis=0)
    text_density = []
    paper_transition = []
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        xy = a + (b - a) * np.linspace(0.08, 0.92, 80)[:, None]
        normal = center - (a + b) / 2
        normal /= max(np.linalg.norm(normal), 1e-6)
        offset = max(4, 0.025 * d)
        inner = np.rint(xy + normal * offset).astype(int)
        outer = np.rint(xy - normal * offset).astype(int)
        inner[:, 0] = inner[:, 0].clip(0, w - 1)
        inner[:, 1] = inner[:, 1].clip(0, h - 1)
        text_density.append(float(np.mean(text_mask[inner[:, 1], inner[:, 0]] > 0)))
        valid = (
            (outer[:, 0] >= 0)
            & (outer[:, 0] < w)
            & (outer[:, 1] >= 0)
            & (outer[:, 1] < h)
        )
        if valid.sum() > 30:
            outer = np.clip(outer, [0, 0], [w - 1, h - 1])
            paper_transition.append(
                float(
                    np.mean(paper_like[inner[valid, 1], inner[valid, 0]])
                    - np.mean(paper_like[outer[valid, 1], outer[valid, 0]])
                )
            )
    return max(text_density) > PAGE_BOUNDARY_TEXT_THRESHOLD and (
        not paper_transition or np.median(paper_transition) < PAGE_MIN_PAPER_TRANSITION
    )


def detect_page(im: np.ndarray) -> tuple[dict[str, Any], np.ndarray]:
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
    # Paper-like pixels (bright, unsaturated) for the inner-band check of each side.
    paper_like = (gray > max(65.0, otsu * 0.9)) & (hsv[..., 1] < 65)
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
                    support, contrast, paper_band = [], [], []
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
                        # Just inside a true page edge there is paper; inside an edge
                        # that belongs to the background (a table, a wall) there is not.
                        band = np.rint(xy + normal * max(6, 0.03 * d)).astype(int)
                        band[:, 0] = band[:, 0].clip(0, w - 1)
                        band[:, 1] = band[:, 1].clip(0, h - 1)
                        paper_band.append(float(np.mean(paper_like[band[:, 1], band[:, 0]])))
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
    boundary_conflict = False
    if found and best["features"]["border"] >= PAGE_BORDER_VETO_THRESHOLD:
        text_mask, _, _ = text_evidence(work, side=1000)
        boundary_conflict = _boundary_text_conflict(
            np.asarray(best["corners"], dtype=np.float32), text_mask, paper_like, d
        )
        found = not boundary_conflict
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
        else "boundary_text_conflict"
        if boundary_conflict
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


def refine_boundary(q: np.ndarray, edges: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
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


def boundary_dewarp(
    source: np.ndarray, image: np.ndarray, matrix: np.ndarray, contour: list
) -> tuple[np.ndarray, dict, np.ndarray | None]:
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


def projection_skew(gray: np.ndarray) -> tuple[float, dict[str, Any]]:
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


def estimate_skew(gray: np.ndarray) -> tuple[float, dict[str, Any]]:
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


def page_summary(page: dict[str, Any]) -> dict[str, Any]:
    out = dict(
        found=bool(page["found"]), reason=page["reason"], score=round(float(page["score"]), 3)
    )
    if page["found"]:
        out["method"] = page.get("method") or page["top_candidates"][0]["method"]
        out["corners"] = np.round(np.asarray(page["corners"], float), 1).tolist()
    return out


def detect_rgb(image: np.ndarray, info: dict | None, ai_fallback: bool = False) -> dict[str, Any]:
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    page, _ = detect_page(bgr)
    if ai_fallback and not page["found"]:
        from .page_ai import docaligner_corners

        q = docaligner_corners(bgr)
        if q is not None:
            page = dict(page, found=True, reason="docaligner", method="docaligner", corners=q.tolist())
    if info is not None:
        info["page"] = page_summary(page)
        if not page["found"]:
            info["skipped"] = page["reason"]
    return page


def crop_rgb(image: np.ndarray, info: dict | None = None) -> np.ndarray:
    image = as_rgb(image)
    page = detect_rgb(image, info)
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


def rectify_rgb(image: np.ndarray, info: dict | None = None, aspect: str = "quad", ai_fallback: bool = False) -> np.ndarray:
    if aspect not in ("quad", "a4"):
        raise ValueError("aspect must be 'quad' or 'a4'")
    image = as_rgb(image)
    page = detect_rgb(image, info, ai_fallback)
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
