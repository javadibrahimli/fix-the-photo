import cv2
import numpy as np

from .imaging import quarter_turn, rotate_expand, small
from .orientation.evidence import text_evidence
from .geometry import projection_skew

DARK_PAGE_MEDIAN = 100


def text_block_box(im: np.ndarray, pad: float = 0.04) -> tuple[int, int, int, int] | None:
    _, centers, stats = text_evidence(im, 1300)
    if len(stats) < 20:
        return None
    f = max(im.shape[:2]) / min(1300, max(im.shape[:2]))
    unit = float(np.median(stats[:, 3]))
    h, w = int(round(im.shape[0] / f)), int(round(im.shape[1] / f))
    marks = np.zeros((h, w), np.uint8)
    for x, y, ww, hh, _ in stats:
        marks[y:y + hh, x:x + ww] = 255
    k = max(3, int(5 * unit))
    n, labels, st, _ = cv2.connectedComponentsWithStats(cv2.dilate(marks, np.ones((k, k), np.uint8)), 8)
    if n < 2:
        return None
    owner = labels[centers[:, 1].astype(int).clip(0, h - 1), centers[:, 0].astype(int).clip(0, w - 1)]
    counts = np.bincount(owner, minlength=n)
    keep = [i for i in range(1, n) if counts[i] >= 0.15 * len(centers)] or [int(np.argmax(counts[1:]) + 1)]
    x0, y0 = min(st[i, 0] for i in keep), min(st[i, 1] for i in keep)
    x1, y1 = max(st[i, 0] + st[i, 2] for i in keep), max(st[i, 1] + st[i, 3] for i in keep)
    px, py = pad * (x1 - x0), pad * (y1 - y0)
    x0, y0 = max(0, int((x0 - px) * f)), max(0, int((y0 - py) * f))
    x1, y1 = min(im.shape[1], int((x1 + px) * f)), min(im.shape[0], int((y1 + py) * f))
    if (x1 - x0) * (y1 - y0) < 0.05 * im.shape[0] * im.shape[1]:
        return None
    return x0, y0, x1, y1


def otsu_paper_region(im: np.ndarray) -> dict | None:
    f = 1000 / max(im.shape[:2])
    g = cv2.cvtColor(cv2.resize(im, None, fx=f, fy=f, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2GRAY)
    k = max(9, int(0.025 * max(g.shape)) | 1)
    background = cv2.GaussianBlur(cv2.morphologyEx(g, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8)), (0, 0), 3)
    _, bright = cv2.threshold(background, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bright = cv2.morphologyEx(bright, cv2.MORPH_OPEN, np.ones((k, k), np.uint8))
    n, labels, st, _ = cv2.connectedComponentsWithStats(bright, 8)
    if n < 2:
        return None
    i = 1 + int(np.argmax(st[1:, 4]))
    share = st[i, 4] / g.size
    if share < 0.08 or share > 0.93:
        return None
    points = np.column_stack(np.nonzero(labels == i)[::-1]).astype(np.float32)
    _, (w, h), angle = cv2.minAreaRect(points)
    return dict(mask=(labels == i).astype(np.uint8) * 255, angle=float(angle), fill=float(st[i, 4] / max(w * h, 1)))


def fallback_view(im: np.ndarray) -> tuple[np.ndarray, dict]:
    log = dict(paper=False, angle=0.0, fine=0.0, inverted=False)
    paper = otsu_paper_region(im)
    out = im
    if paper is not None and paper["fill"] > 0.6:
        angle = (paper["angle"] + 45) % 90 - 45
        mask = cv2.resize(paper["mask"], (im.shape[1], im.shape[0]), interpolation=cv2.INTER_NEAREST)
        if abs(angle) >= 1.0:
            out, m = rotate_expand(im, angle)
            mask = cv2.warpAffine(mask, m[:2], (out.shape[1], out.shape[0]), flags=cv2.INTER_NEAREST)
        ys, xs = np.nonzero(mask)
        out = out[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        log.update(paper=True, angle=round(angle, 1))
    else:
        box = text_block_box(im)
        if box:
            x0, y0, x1, y1 = box
            out = im[y0:y1, x0:x1]
    angle, best = 0.0, None
    for turned in (False, True):
        g = cv2.cvtColor(quarter_turn(out, 90)[0] if turned else out, cv2.COLOR_BGR2GRAY)
        a, skew = projection_skew(g)
        if a and (best is None or skew["improvement_ratio"] > best):
            angle, best = a, skew["improvement_ratio"]
    if angle:
        out = rotate_expand(out, angle)[0]
        log["fine"] = round(angle, 1)
    if np.median(cv2.cvtColor(small(out, 800), cv2.COLOR_BGR2GRAY)) < DARK_PAGE_MEDIAN:
        out = 255 - out
        log["inverted"] = True
    return out, log
