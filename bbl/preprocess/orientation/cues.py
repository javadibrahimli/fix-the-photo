from __future__ import annotations

from typing import Any

import cv2
import numpy as np

from ..imaging import quarter_turn, sauvola
from .evidence import text_evidence


def axis_orientation(im: np.ndarray) -> dict[str, Any]:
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


# minimum |direction score| and same-line characters for an up/down decision, tuned on rotated clean images
DIRECTION_MIN_SCORE = 0.20
DIRECTION_MIN_CHARS = 30
DIRECTION_SIDE = 1300  # analysis resolution (longer side, pixels)


def text_direction(im: np.ndarray, side: int = DIRECTION_SIDE) -> dict[str, Any]:
    _, centers, stats = text_evidence(im, side)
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
PAIR_BLOCK = 20_000_000


def punctuation_votes(im: np.ndarray, side: int = DIRECTION_SIDE) -> dict[str, int]:
    scale = side / max(im.shape[:2])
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
    all_marks, gi = np.flatnonzero(mark), np.flatnonzero(glyph)
    if len(all_marks) == 0 or len(gi) < 2:
        return out
    gx0, gx1, gy0, gy1, gh = x0[gi], x1[gi], y0[gi], y1[gi], h[gi]
    partner = (glyph | mark) & (w < 1.5 * unit)
    # marks are scored in blocks so a noisy photo with many components cannot exhaust memory
    step = max(1, PAIR_BLOCK // len(x0))
    for start in range(0, len(all_marks), step):
        mi = all_marks[start:start + step]
        votes = mark_votes(mi, x0, x1, y0, y1, partner, gx0, gx1, gy0, gy1, gh, unit)
        out["up"] += votes[0]
        out["down"] += votes[1]
    return out


def mark_votes(mi, x0, x1, y0, y1, partner, gx0, gx1, gy0, gy1, gh, unit) -> tuple[int, int]:
    mx0, mx1, my0, my1 = x0[mi], x1[mi], y0[mi], y1[mi]
    mcy = (my0 + my1) / 2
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
    return int((valid & (position > 0.65)).sum()), int((valid & (position < 0.35)).sum())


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


def cascade_orientation(
    im: np.ndarray, *, axis_hint: dict[str, Any] | None = None
) -> dict[str, Any]:
    turned_im = quarter_turn(im, 90)[0]
    as_is, turned = text_direction(im), text_direction(turned_im)
    p_as_is, p_turned = punctuation_votes(im), punctuation_votes(turned_im)
    axis_info = axis_orientation(im) if axis_hint is None else axis_hint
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
