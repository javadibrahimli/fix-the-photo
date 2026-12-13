from pathlib import Path

import cv2
import numpy as np

from ..fallback import fallback_view
from ..imaging import as_rgb, quarter_turn
from .charshape import character_components, character_features, rotation_log_likelihood
from .cues import DIRECTION_SIDE, axis_orientation, bar_direction, punctuation_votes, text_direction

MODEL = Path(__file__).parent / "models" / "fusion.npz"
TURN_THRESHOLD = 0.6
SMALL_GLYPH_PX = 7
MIN_FALLBACK_CHARS = 30
_weights: dict | None = None


def weights() -> dict:
    global _weights
    if _weights is None:
        _weights = dict(np.load(MODEL))
    return _weights


def analysis_side(im: np.ndarray, stats=None) -> int:
    if stats is None:
        _, stats = character_components(im, DIRECTION_SIDE)
    if len(stats) < 10:
        return DIRECTION_SIDE
    height = float(np.median(stats[:, 3]))
    long = max(im.shape[:2])
    if height < SMALL_GLYPH_PX and long > DIRECTION_SIDE:
        return int(min(2 * DIRECTION_SIDE, long, DIRECTION_SIDE * SMALL_GLYPH_PX / max(height, 2)))
    return DIRECTION_SIDE


def glyph_aspect(stats: np.ndarray) -> float:
    w, h = stats[:, 2].astype(float), stats[:, 3].astype(float)
    keep = (np.maximum(w, h) >= 5) & (stats[:, 4] >= 10)
    return float(np.median(np.log(h[keep] / w[keep]))) if keep.sum() >= 20 else 0.0


def analysis_view(im: np.ndarray, page_found: bool) -> tuple[np.ndarray, str]:
    if page_found:
        return im, "page"
    view, _ = fallback_view(im)
    n_raw = len(character_components(im, DIRECTION_SIDE)[1])
    n_view = len(character_components(view, DIRECTION_SIDE)[1])
    if n_view < 0.5 * n_raw or n_view < MIN_FALLBACK_CHARS:
        return im, "photo"
    return view, "fallback"


def cue_values(im: np.ndarray, side: int) -> dict:
    d = text_direction(im, side)
    p = punctuation_votes(im, side)
    b = bar_direction(im)
    a = axis_orientation(im)
    return dict(g_comp=d["components"], g_used=d["used"], g_score=d["score"], g_acc=d["accepted"],
                p_up=p["up"], p_down=p["down"], b_n=b["bars"], b_score=b["score"], b_spread=b["spread"], b_acc=b["accepted"],
                a_acc=a["accepted"], a_ratio=a.get("vertical_to_horizontal_ratio", np.nan),
                a_row=a.get("row_energy", np.nan), a_col=a.get("column_energy", np.nan))


def orientation_evidence(im: np.ndarray, page_found: bool) -> dict:
    view, kind = analysis_view(im, page_found)
    return _view_evidence(view, kind)


def _view_evidence(view: np.ndarray, kind: str, side: int | None = None) -> dict:
    labels, stats = character_components(view, side or DIRECTION_SIDE)
    if side is None:
        side = analysis_side(view, stats)
        if side != DIRECTION_SIDE:
            labels, stats = character_components(view, side)
    features = character_features(labels, stats)
    scores = rotation_log_likelihood(features) if len(features) else np.zeros(4)
    return dict(kind=kind, side=side, aspect=glyph_aspect(stats), votes=scores, n_votes=len(features),
                as_is=cue_values(view, side), turned=cue_values(quarter_turn(view, 90)[0], side))


def _line_support(c: dict) -> list[float]:
    used = np.log1p(c["g_used"])
    return [used, used * abs(c["g_score"]), np.log1p(c["p_up"] + c["p_down"]),
            np.log1p(abs(c["p_up"] - c["p_down"])), np.log1p(c["g_comp"])]


def axis_features(e: dict) -> np.ndarray:
    a, t, s, n = e["as_is"], e["turned"], e["votes"], max(e["n_votes"], 1)
    ratio = np.log(a["a_ratio"]) if a["a_ratio"] and np.isfinite(a["a_ratio"]) and a["a_ratio"] > 0 else 0.0
    energy = np.log((a["a_col"] + 1e-3) / (a["a_row"] + 1e-3)) if a["a_col"] is not None and np.isfinite(a["a_col"]) else 0.0
    vote = (np.logaddexp(s[0], s[2]) - np.logaddexp(s[1], s[3])) / n if e["n_votes"] >= 20 else 0.0
    support = [u - v for u, v in zip(_line_support(a), _line_support(t))]
    return np.array(support + [ratio, energy, float(a["a_acc"]), vote * 5, e["aspect"]])


def direction_features(e: dict, vertical: bool) -> np.ndarray:
    c, s, n = (e["turned"] if vertical else e["as_is"]), e["votes"], max(e["n_votes"], 1)
    up, down = (3, 1) if vertical else (0, 2)
    vote = (s[up] - s[down]) / n if e["n_votes"] >= 20 else 0.0
    net = c["p_up"] - c["p_down"]
    bars = c["b_score"] * float(c["b_acc"]) * (e["kind"] == "page")
    return np.array([c["g_score"] * min(c["g_used"], 150) / 150, net / (c["p_up"] + c["p_down"] + 2),
                     np.sign(net) * np.log1p(abs(net)), bars, vote * 5, np.clip(vote * 5, -1, 1)])


def _sigmoid(z: float) -> float:
    return float(1 / (1 + np.exp(-z)))


def rotation_probabilities(e: dict) -> dict[int, float]:
    w = weights()
    vertical = _sigmoid(axis_features(e) @ w["axis_coef"] + w["axis_intercept"][0])
    upright = _sigmoid(direction_features(e, False) @ w["dir_coef"] + w["dir_intercept"][0])
    sideways = _sigmoid(direction_features(e, True) @ w["dir_coef"] + w["dir_intercept"][0])
    return {0: (1 - vertical) * upright, 180: (1 - vertical) * (1 - upright), 90: vertical * sideways, 270: vertical * (1 - sideways)}


# Preserve a native decision with 3:1 odds against all other classes combined.
RECHECK_THRESHOLD = 0.75
OCR_THRESHOLD = 0.90


def _second_view(view: np.ndarray, e: dict) -> dict[int, float] | None:
    # A second scale changes binarization and component splits. Swapping
    # axes also counteracts the axis classifier's asymmetric features.
    long = max(view.shape[:2])
    side = min(2000, round(1.6 * min(long, e["side"])))
    if side <= 1.1 * min(long, e["side"]):
        side = round(.8 * e["side"])
    probe = cv2.rotate(view, cv2.ROTATE_90_CLOCKWISE)
    if long < side:
        probe = cv2.resize(probe, None, fx=side / long, fy=side / long, interpolation=cv2.INTER_CUBIC)
    alt = _view_evidence(probe, e["kind"], side)
    if alt["n_votes"] < 20:
        return None
    return {(turn + 90) % 360: p for turn, p in rotation_probabilities(alt).items()}


def estimate_rotation(im: np.ndarray, page_found: bool) -> dict:
    view, kind = analysis_view(im, page_found)
    e = _view_evidence(view, kind)
    probs = rotation_probabilities(e)
    initial = max(probs.values())
    alt = None
    if initial < RECHECK_THRESHOLD and e["n_votes"] >= 20:
        alt = _second_view(view, e)
        if alt:
            probs = {k: (p + alt[k]) / 2 for k, p in probs.items()}
    best = max(probs, key=probs.get)
    confident = probs[best] >= TURN_THRESHOLD and e["n_votes"] >= 10
    return dict(clockwise=best if confident else 0, confident=bool(confident), probability=round(probs[best], 3),
                view=kind, characters=e["n_votes"], rechecked=bool(alt), first_score=round(initial, 3))


def tesseract_rotation(bgr: np.ndarray) -> tuple[int, str] | None:
    from .ocr import reading_orientation

    r = reading_orientation(bgr, mode="auto")
    if r["method"] in ("tesseract_osd", "tesseract_four_rotation_readability"):
        return int(r["clockwise"]) % 360, r["method"]
    return None


def resolve_rotation(bgr: np.ndarray, page_found: bool, *, ai_fallback: bool, ensemble: bool,
                     rgb: np.ndarray | None = None) -> dict:
    """Decide once so the scan pipeline can compose its own transform matrix."""
    r = estimate_rotation(bgr, page_found)
    uncertain = not r["confident"] or r["probability"] < OCR_THRESHOLD
    # A fallback crop has no verified page boundary and needs stronger evidence.
    check_view = not page_found and r["probability"] < .95
    decision = None
    if ensemble and (uncertain or check_view) and r["characters"] >= 20:
        from .document import document_rotation

        decision = document_rotation(rgb if rgb is not None else cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    if decision:
        r.update(clockwise=decision["clockwise"], confident=True, fallback=decision["method"],
                 model_score=decision["score"], classical_probability=r.pop("probability"))
    elif ai_fallback and uncertain:
        # neural OCR (Tesseract LSTM) decides only when the classical evidence is too weak
        t = tesseract_rotation(bgr)
        r["fallback"] = t[1] if t else "none"
        if t:
            r["clockwise"] = t[0]
            r["confident"] = True
            r["classical_probability"] = r.pop("probability")
    return r


def orient_rgb(image: np.ndarray, info: dict | None = None, page_found: bool = False, ai_fallback: bool = False,
               ensemble: bool = False) -> np.ndarray:
    image = as_rgb(image)
    bgr = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    r = resolve_rotation(bgr, page_found, ai_fallback=ai_fallback, ensemble=ensemble, rgb=image)
    if info is not None:
        info["orientation"] = r
        if not r["clockwise"]:
            info["skipped"] = "upright" if r["confident"] else "not confident"
    return quarter_turn(image, r["clockwise"])[0] if r["clockwise"] else image
