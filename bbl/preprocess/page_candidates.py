# page evidence beyond the corner search: pages cut by the image frame, and a veto for quads on the desk

from itertools import combinations

import cv2
import numpy as np

from .imaging import order_quad


def _side_samples(q, shape, start=0.08, stop=0.92):
    d = min(shape)
    for a, b in zip(q, np.roll(q, -1, axis=0)):
        v = b - a
        xy = a + np.linspace(start, stop, 80)[:, None] * v
        normal = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        offset = normal * max(3, 0.017 * d)
        yield xy, xy + offset, xy - offset


def _sample(image, xy):
    x, y = np.rint(xy).astype(int).T
    return image[y.clip(0, image.shape[0] - 1), x.clip(0, image.shape[1] - 1)]


def _interior_tiles(q, image):
    axis = np.linspace(0.12, 0.88, 72)
    u, v = np.meshgrid(axis, axis)
    top = (1 - u[..., None]) * q[0] + u[..., None] * q[1]
    bottom = (1 - u[..., None]) * q[3] + u[..., None] * q[2]
    grid = (1 - v[..., None]) * top + v[..., None] * bottom
    pixels = _sample(image, grid.reshape(-1, 2)).reshape(72, 72)
    return pixels.reshape(6, 12, 6, 12).mean(axis=(1, 3))


def isolated_frame_corners(q: np.ndarray, shape: tuple[int, int]) -> bool:
    # single corners on opposite frame edges, without a whole frame side between them
    h, w = shape
    contacts = np.column_stack(
        (q[:, 0] < 4, q[:, 0] >= w - 4, q[:, 1] < 4, q[:, 1] >= h - 4)
    )
    for first, second in ((0, 1), (2, 3)):
        ends = contacts[:, [first, second]]
        if contacts.sum() == 2 and np.all(ends.sum(axis=0) == 1):
            a, b = np.argmax(ends, axis=0)
            if abs(a - b) == 2:
                return True
    return False


def boundary_surface_conflict(q, distance, paper):
    # a straight-edge quad without distributed edge support or a paper interior
    d = min(paper.shape)
    weak_sides = []
    doubtful_margins = []
    for xy, inner, _ in _side_samples(q, paper.shape):
        support = _sample(distance, xy) < max(2, 0.008 * d)
        unsupported = sum(part.mean() < 0.20 for part in np.array_split(support, 4))
        weak_sides.append(unsupported >= 2 and support.mean() < 0.55)
        doubtful_margins.append(_sample(paper, inner).mean() < 0.55)
    # opposite weak sides with non-paper margins, or a mostly non-paper interior: the quad follows the background
    outside = np.asarray(weak_sides) & doubtful_margins
    tiles = _interior_tiles(q, paper)
    return bool(
        np.any(outside & np.roll(outside, 2))
        or (any(weak_sides) and np.mean(tiles >= 0.45) < 0.60)
    )


def _frame_quad(lines, width, height, margin=0):
    # intersect four supporting lines; reject intersections outside the image
    points = np.cross(lines, np.roll(lines, -1, axis=0))
    if np.any(np.abs(points[:, 2]) < 1e-6):
        return
    points = points[:, :2] / points[:, 2:]
    if np.any(points < -3 - margin) or np.any(
        points > [width + 2 + margin, height + 2 + margin]
    ):
        return
    q = order_quad(points if margin else np.clip(points, 0, [width - 1, height - 1]))
    if cv2.isContourConvex(q) and np.linalg.norm(
        np.roll(q, -1, axis=0) - q, axis=1
    ).min() > 0.14 * min(width, height):
        return q


def _inward_lines(lines, center):
    lines = np.asarray(lines)
    lines = lines * np.where(lines @ [*center, 1] >= 0, 1, -1)[:, None]
    order = np.argsort(np.arctan2(lines[:, 1], lines[:, 0]))
    return lines[order]


def _curved_clipped_quad(visible, contour, width, height):
    # when the far edge bows out, bound it by the measured silhouette
    coords = contour.reshape(-1, 2)
    center = coords.mean(axis=0)
    d = min(width, height)
    for sides in combinations(visible, 3):
        lines = _inward_lines(sides, center)
        for i, near in enumerate(lines):
            left, right = np.delete(lines, i, axis=0)
            if (
                left[:2] @ right[:2] > -0.80
                or max(abs(left[:2] @ near[:2]), abs(right[:2] @ near[:2])) > 0.35
            ):
                continue
            projection = coords @ near[:2]
            extent = np.percentile(projection, 99)
            far = [*(-near[:2]), extent]
            q = _frame_quad(
                _inward_lines([*lines, far], center), width, height, margin=0.16 * d
            )
            if q is not None and np.any((q < 0) | (q > [width - 1, height - 1])):
                yield q


def clipped_candidates(masks, distance):
    # visible sides from Hough segments, missing sides from the image frame
    h, w = distance.shape
    d = min(h, w)
    frame = np.float32([[1, 0, 0], [0, 1, 0], [1, 0, 1 - w], [0, 1, 1 - h]])
    proposals = []
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:2]:
            area_fraction = cv2.contourArea(contour) / (w * h)
            if not 0.24 < area_fraction < 0.94:
                continue
            coords = contour.reshape(-1, 2)
            if not np.any((coords <= 1) | (coords >= [w - 2, h - 2])):
                continue
            boundary = np.zeros_like(mask)
            cv2.drawContours(boundary, [contour], -1, 255, 1)
            boundary[:4] = boundary[-4:] = boundary[:, :4] = boundary[:, -4:] = 0
            # only segments that follow both the silhouette and a physical edge vote
            boundary[distance > max(3, 0.009 * d)] = 0
            segments = cv2.HoughLinesP(
                boundary,
                1,
                np.pi / 180,
                max(12, int(0.04 * d)),
                minLineLength=0.17 * d,
                maxLineGap=0.05 * d,
            )
            if segments is None:
                continue
            visible = []
            ranked = sorted(
                segments.reshape(-1, 4),
                key=lambda seg: -np.linalg.norm(seg[:2] - seg[2:]),
            )
            for segment in ranked:
                line = np.cross([*segment[:2], 1], [*segment[2:], 1]).astype(float)
                line /= np.linalg.norm(line[:2])
                midpoint = (segment[:2] + segment[2:]) / 2
                if any(
                    abs(old @ [*midpoint, 1]) < 0.025 * d
                    and abs(old[:2] @ line[:2]) > 0.98
                    for old in visible
                ):
                    continue
                visible.append(line)
                if len(visible) == 7:
                    break
            center = coords.mean(axis=0)
            hypotheses = list(_curved_clipped_quad(visible, contour, w, h))
            for frame_count in (1, 2):
                for physical in combinations(visible, 4 - frame_count):
                    for border in combinations(frame, frame_count):
                        lines = _inward_lines([*physical, *border], center)
                        q = _frame_quad(lines, w, h)
                        if q is not None:
                            hypotheses.append(q)
            frame_polygon = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
            reference = cv2.convexHull(contour).astype(np.float32)
            reference_area = cv2.contourArea(reference)
            for q in hypotheses:
                visible_area, visible_quad = cv2.intersectConvexConvex(q, frame_polygon)
                if (
                    visible_quad is None
                    or not 0.82 < visible_area / reference_area < 1.15
                ):
                    continue
                overlap, _ = cv2.intersectConvexConvex(visible_quad, reference)
                iou = overlap / (visible_area + reference_area - overlap)
                if iou >= 0.90:
                    vectors = np.roll(q, -1, axis=0) - q
                    tangents = vectors / np.linalg.norm(vectors, axis=1)[:, None]
                    skew = np.max(
                        np.abs(np.sum(tangents * np.roll(tangents, -1, axis=0), axis=1))
                    )
                    outside = np.maximum(-q, q - [w - 1, h - 1]).max()
                    proposals.append(
                        (
                            float(iou - 0.12 * skew - 0.30 * max(0, outside) / d),
                            q,
                            contour,
                        )
                    )
    return proposals


def clipped_page_candidate(blur, edges, sources):
    low_edges = edges | cv2.Canny(blur, 10, 26)
    distance = cv2.distanceTransform(np.uint8(low_edges == 0), cv2.DIST_L2, 3)
    options = clipped_candidates([mask for mask, method in sources if method.startswith("paper_")], distance)
    if not options:
        return None
    score, q, contour = max(options, key=lambda option: option[0])
    h, w = blur.shape
    # a clearly different quad with almost the same score: no decision
    if any(
        other_score >= 0.985 * score and np.mean(np.linalg.norm(q - other_quad, axis=1)) > 0.08 * min(h, w)
        for other_score, other_quad, _ in options
    ):
        return None
    return dict(
        method="clipped_hough_frame",
        corners=q.tolist(),
        score=score,
        area_fraction=cv2.contourArea(q) / (w * h),
        silhouette=contour.reshape(-1, 2)[:: max(1, len(contour) // 600)].tolist(),
    )
