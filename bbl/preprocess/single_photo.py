import csv
import io
import subprocess

import cv2
import numpy as np

from .geometry import order_quad


def _protect_edges(image, quad):
    # Measure all four outer strips at the same scale in page coordinates.
    square = np.float32([[120, 120], [720, 120], [720, 720], [120, 720]])
    transform = cv2.getPerspectiveTransform(np.float32(quad), square)
    gray = cv2.warpPerspective(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), transform, (840, 840)
    )
    light = cv2.dilate(gray, np.ones((13, 13), np.uint8))
    normalized = cv2.divide(gray, light.clip(25), scale=240)
    ink = cv2.morphologyEx(normalized, cv2.MORPH_BLACKHAT, np.ones((9, 9), np.uint8))
    offsets = []
    for side in range(4):
        mask = np.rot90(ink, side)[:114, 150:690] > 55
        field = np.rot90(light, side)
        inside = np.median(field[130:190, 150:690])
        paper = abs(field[:114, 150:690].astype(float) - inside) < 0.24 * inside
        stats = cv2.connectedComponentsWithStats((mask & paper).astype("uint8"))[2][1:]
        glyphs = [
            y
            for x, y, w, h, a in stats
            if 2 <= w <= 22 and 2 <= h <= 22 and 6 <= a <= 150
        ]
        offsets.append(
            int(min(120, 135 - np.percentile(glyphs, 5)))
            if 20 <= len(glyphs) <= 400 and paper.mean() > 0.55
            else 0
        )
    t, r, b, left = offsets
    if not any(offsets):
        return quad
    expanded = square + np.float32([[-left, -t], [r, -t], [r, b], [-left, b]])
    result = cv2.perspectiveTransform(expanded[None], np.linalg.inv(transform))[0]
    result = np.clip(result, 0, np.array(image.shape[1::-1]) - 1).astype(np.float32)
    if not cv2.isContourConvex(result) or cv2.contourArea(
        result
    ) > 1.32 * cv2.contourArea(quad):
        return quad
    # Clipping a perspective expansion at the frame can cut off the old corners.
    if any(
        cv2.pointPolygonTest(result, tuple(map(float, pt)), True) < -0.01 for pt in quad
    ):
        return quad
    return result


def _bar_baseline_turn(image):
    scale = min(1.0, 1440 / max(image.shape[:2]))
    if scale < 1:
        image = cv2.resize(
            image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA
        )
    _, saturation, value = cv2.split(cv2.cvtColor(image, cv2.COLOR_RGB2HSV))
    ink = ((saturation > 85) & (value > 25)).astype(np.uint8)
    mask = cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    x, y, w, h, area = stats.astype(float).T
    keep = (h > 0.14 * len(mask)) & (h > 2 * w) & (area > 0.55 * w * h)
    if keep.sum() < 6:
        return None
    centers = x[keep] + w[keep] / 2
    widths = w[keep]
    spacing = np.diff(np.sort(centers))
    if widths.std() > 0.25 * widths.mean() or spacing.std() > 0.25 * spacing.mean():
        return None

    def residual(edge):
        line = np.polyfit(centers, edge, 1)
        return np.percentile(abs(edge - np.polyval(line, centers)), 80)

    top = residual(y[keep])
    bottom = residual((y + h)[keep])
    length = np.median(h[keep])
    if min(top, bottom) > 0.025 * length or max(top, bottom) < max(
        0.045 * length, 3 * min(top, bottom)
    ):
        return None
    return 180 if top < bottom else 0


def _fold_overflow(image, quad):
    target = np.float32([[300, 300], [700, 300], [700, 700], [300, 700]])
    matrix = cv2.getPerspectiveTransform(np.float32(quad), target)
    gray = cv2.warpPerspective(
        cv2.cvtColor(image, cv2.COLOR_RGB2GRAY), matrix, (1000, 1000)
    )
    light = cv2.dilate(gray, np.ones((11, 11), np.uint8))
    ink = cv2.divide(gray, light.clip(20), scale=240) < 165
    for side in range(4):
        field = np.rot90(light, side)[:, 330:670]
        inside = np.median(field[310:390])
        if inside < 25:
            continue

        def printed(y):
            paper = abs(field[y : y + 95].astype(float) - inside) < 0.32 * inside
            mask = np.rot90(ink, side)[y : y + 95, 330:670] & paper
            stats = cv2.connectedComponentsWithStats(mask.astype(np.uint8))[2][1:]
            n = sum(
                2 <= w <= 25 and 2 <= h <= 25 and 5 <= a <= 180
                for _, _, w, h, a in stats
            )
            return paper.mean() > 0.65 and n >= 12

        if printed(90) and printed(195):
            return True
    return False


def _tracks(rgb):
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    h, w = gray.shape
    ink = cv2.morphologyEx(gray, cv2.MORPH_BLACKHAT, np.ones((11, 1), np.uint8))
    profiles = np.array(
        [np.mean(v > 50, axis=1) for v in np.array_split(ink, 17, axis=1)]
    )
    paths = []
    # Seed independent rules at the center, then follow each in both directions.
    for center in np.flatnonzero(profiles[8] > 0.52):
        if (
            center < 0.1 * h
            or center > 0.9 * h
            or (paths and center - paths[-1][8] < 0.04 * h)
        ):
            continue
        path = np.full(17, center)
        for direction in (-1, 1):
            for j in range(8 + direction, 17 if direction == 1 else -1, direction):
                y = path[j - direction]
                lo = max(0, y - 6)
                path[j] = lo + np.argmax(profiles[j, lo : y + 7])
        if np.min(profiles[np.arange(17), path]) > 0.35:
            paths.append(path)
    return np.array(paths)


def _deformation(paths, h):
    if len(paths) < 4:
        return None
    x = np.linspace(-1, 1, 17)
    design = np.column_stack([np.ones(17), x])
    residual = paths - (design @ np.linalg.lstsq(design, paths.T, rcond=None)[0]).T
    shared = np.median(residual, axis=0)
    if np.ptp(shared) < 2 or np.ptp(shared) > 0.05 * h:
        return None
    # Penalize second differences across the page while retaining local curvature.
    delta = np.diff(np.eye(17), 2, axis=0)
    shift = np.linalg.solve(
        np.eye(17) + 4 * delta.T @ delta, (0.6 * residual + 0.4 * shared).T
    ).T
    anchors = np.r_[0, paths[:, 8], h - 1]
    disp = np.vstack([np.zeros(17), shift, np.zeros(17)])
    if np.max(abs(np.diff(disp, axis=0) / np.diff(anchors)[:, None])) > 0.18:
        return None
    return np.stack(
        [np.interp(np.arange(h), anchors, v) for v in disp.T], axis=1
    ).astype("float32")


def _bend(p):
    x = np.linspace(-1, 1, 17)
    fit = np.polyfit(x, p.T, 1)
    return float(np.mean(abs(p - (x[:, None] * fit[0] + fit[1]).T)))


def _measure(a, paths):
    candidate = _tracks(a)
    if len(candidate) < len(paths):
        return None
    j = np.argmin(abs(candidate[:, 8, None] - paths[:, 8]), axis=0)
    if len(set(j)) != len(paths) or abs(candidate[j, 8] - paths[:, 8]).max() > 8:
        return None
    return _bend(candidate[j])


def _score(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    buf = cv2.imencode(".png", gray)[1].tobytes()
    data = subprocess.run(
        ["tesseract", "stdin", "stdout", "-l", "eng", "--psm", "11", "tsv"],
        input=buf,
        capture_output=True,
        check=True,
        timeout=30,
    )
    words = []
    for r in csv.DictReader(
        io.StringIO(data.stdout.decode()), delimiter="\t", quoting=csv.QUOTE_NONE
    ):
        token = r["text"] or ""
        if float(r["conf"]) >= 75 and sum(c.isalnum() for c in token) >= 2:
            words.append(min(8, len(token)))
    return sum(words), len(words)


def _choose(scores, previous):
    # Require a minimum amount of text and a twofold lead over the runner-up.
    order = np.argsort([x[0] for x in scores])
    a, b = order[-1], order[-2]
    if scores[a][1] >= 4 and scores[a][0] >= max(18, 2 * scores[b][0]):
        return int(a) * 90
    return previous


def readable(
    image: np.ndarray, base: dict, found: bool, threshold: float = 0.90
) -> tuple[int, str]:
    old = base["clockwise"]
    if base["confident"] and base["probability"] >= threshold:
        return old, "confident"
    if not found and not base["confident"] and _bar_baseline_turn(image) == 180:
        return 180, "bars"
    scale = min(1, 900 / max(image.shape[:2]))
    view = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    try:
        scores = [_score(np.rot90(view, -i)) for i in range(4)]
    except (OSError, subprocess.SubprocessError):
        return old, "ocr_unavailable"
    new = _choose(scores, old)
    return new, "readability" if new != old else "retain"


def _bent_bar_risk(rect):
    h, w = rect.shape[:2]
    if min(w, h) < 140:
        return False
    hsv = cv2.cvtColor(rect, cv2.COLOR_RGB2HSV)
    mask = ((hsv[:, :, 1] > 90) & (hsv[:, :, 2] > 60)).astype("uint8")
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((3, 5), np.uint8))
    stats = cv2.connectedComponentsWithStats(mask)[2][1:]
    bars = [
        (x, y + height / 2, height)
        for x, y, width, height, a in stats
        if width > 0.065 * w
        and width > 1.25 * height
        and 0.005 * h < height < 0.09 * h
        and a > 0.32 * width * height
        and x < 0.23 * w
    ]
    if len(bars) < 9:
        return False
    x, y, thickness = np.array(bars).T
    if np.ptp(y) < 0.35 * h or np.percentile(x, 10) > 0.17 * w:
        return False
    gaps = np.diff(np.sort(y))
    # A thin horizontal grid can repeat at the same pitch as solid bars.
    if np.median(thickness) < 0.28 * np.median(gaps):
        return False
    if np.median(abs(gaps - np.median(gaps))) > 0.3 * np.median(gaps):
        return False
    residual = x - np.polyval(np.polyfit(y, x, 1), y)
    return bool(np.percentile(residual, 90) - np.percentile(residual, 10) > 0.032 * w)


def _fused_sample(raw, quad, angle, shape, grid):
    h, w = shape[:2]
    corners = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
    inv = cv2.getPerspectiveTransform(corners, np.roll(quad, angle // 90, axis=0))
    y, x = np.indices((h, w), dtype=np.float32)
    y += cv2.resize(grid, (w, h))
    mapping = cv2.perspectiveTransform(np.stack([x, y], axis=-1), inv)
    return cv2.remap(raw, mapping, None, cv2.INTER_CUBIC, borderValue=(255,) * 3)


def _supported_mesh(raw, quad, angle, rect, info):
    h, w = rect.shape[:2]
    if min(h, w) < 140 or max(h, w) >= 32767 or min(h, w) / max(h, w) < 0.03:
        info["skip"] = "size"
        return rect
    scale = min(1.0, 900 / max(h, w))
    shape = (round(h * scale), round(w * scale))
    # Determine the grid on a cheap planar preview, independently of the OCR check.
    corners = np.float32(
        [[0, 0], [shape[1] - 1, 0], [shape[1] - 1, shape[0] - 1], [0, shape[0] - 1]]
    )
    matrix = cv2.getPerspectiveTransform(np.roll(quad, angle // 90, axis=0), corners)
    view = cv2.warpPerspective(raw, matrix, shape[::-1], borderValue=(255,) * 3)
    p = _tracks(view)
    grid = _deformation(p, len(view))
    if grid is None:
        info["skip"] = "line_support"
        return rect
    candidate = _fused_sample(raw, quad, angle, shape, grid)
    residual = _measure(candidate, p)
    if residual is None or residual >= 0.85 * _bend(p):
        info["skip"] = "line_verification"
        return rect
    baseline = _fused_sample(raw, quad, angle, shape, np.zeros_like(grid))
    try:
        a, b = _score(baseline), _score(candidate)
    except (OSError, subprocess.SubprocessError):
        info["skip"] = "ocr_unavailable"
        return rect
    info.update(
        lines=len(p), before=_bend(p), after=residual, ocr_before=a, ocr_after=b
    )
    if b[0] < a[0] or b[1] <= a[1]:
        info["skip"] = "ocr_support"
        return rect
    if scale == 1:
        return candidate
    full = cv2.resize(grid, (17, h)) / scale
    full[[0, -1]] = 0
    if np.max(abs(np.diff(full, axis=0))) > 0.19:
        info["skip"] = "stretch"
        return rect
    return _fused_sample(raw, quad, angle, (h, w), full)


def finish_photo(
    raw: np.ndarray, rect: np.ndarray, page: dict, decision: dict, info: dict
) -> np.ndarray:
    if not page["found"] or page.get("method") == "screen_window":
        info["skip"] = "no_paper"
        return rect
    angle = decision["clockwise"]
    quad = order_quad(page["corners"])
    scale = min(1.0, 900 / max(rect.shape[:2]))
    if (
        angle == 0
        and decision["confident"]
        and _bent_bar_risk(
            cv2.resize(rect, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        )
    ):
        info["veto"] = "curved_bar_baseline"
        return raw
    if page.get("method") == "clipped_hough_frame" and _fold_overflow(raw, quad):
        info["veto"] = "fold"
        return np.rot90(raw, -angle // 90).copy()
    expanded = _protect_edges(raw, quad)
    if not np.array_equal(expanded, quad):
        lengths = np.linalg.norm(expanded - np.roll(expanded, -1, axis=0), axis=1)
        w, h = np.rint(np.maximum(lengths[:2], lengths[2:])).astype(int)
        if angle % 180:
            w, h = h, w
        if (
            min(w, h) < 2
            or max(w, h) >= 32767
            or w * h > 2 * raw.shape[0] * raw.shape[1]
        ):
            info["skip"] = "unsafe_size"
            return rect
        info["expanded"] = expanded.tolist()
        quad = expanded
        target = np.float32([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]])
        mat = cv2.getPerspectiveTransform(np.roll(quad, angle // 90, axis=0), target)
        rect = cv2.warpPerspective(
            raw, mat, (int(w), int(h)), flags=cv2.INTER_CUBIC, borderValue=(255,) * 3
        )
    if np.any(quad < 0) or np.any(quad >= raw.shape[1::-1]):
        info["skip"] = "outside_frame"
        return rect
    return _supported_mesh(raw, quad, angle, rect, info)
