from pathlib import Path

import cv2
import numpy as np

from .evidence import text_evidence

MODEL = Path(__file__).parent / "models" / "charshape.npz"
HOG = cv2.HOGDescriptor((16, 16), (8, 8), (4, 4), (4, 4), 9)
MAX_CHARACTERS = 1500
MAX_ELONGATION = 2.5
MIN_SIZE = 5
MIN_PROBABILITY = 0.03
_weights: dict | None = None


def weights() -> dict:
    global _weights
    if _weights is None:
        _weights = dict(np.load(MODEL))
    return _weights


def character_components(im: np.ndarray, side: int) -> tuple[np.ndarray, np.ndarray]:
    mask = text_evidence(im, side)[0]
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
    return labels, (stats[1:] if n > 1 else np.zeros((0, 5), int))


def hog_features(patch: np.ndarray, w: int, h: int, unit: float) -> np.ndarray:
    m = max(w, h)
    square = np.zeros((m, m), np.uint8)
    square[(m - h) // 2:(m - h) // 2 + h, (m - w) // 2:(m - w) // 2 + w] = patch
    hog = HOG.compute(cv2.resize(square, (16, 16), interpolation=cv2.INTER_AREA)).ravel()
    coarse = cv2.resize(square, (8, 8), interpolation=cv2.INTER_AREA).ravel() / 255.0
    return np.r_[hog, coarse, np.log(w / h), np.log(h / unit), np.log(w / unit)]


def character_features(labels: np.ndarray, stats: np.ndarray) -> np.ndarray:
    if len(stats) == 0:
        return np.zeros((0, 391), np.float32)
    unit = float(np.median(stats[:, 3]))
    ids = np.arange(len(stats))
    if len(ids) > MAX_CHARACTERS:
        ids = np.random.default_rng(0).choice(ids, MAX_CHARACTERS, replace=False)
    rows = []
    for j in ids:
        x, y, w, h, _ = stats[j]
        if max(w, h) / max(min(w, h), 1) > MAX_ELONGATION or max(w, h) < MIN_SIZE:
            continue
        patch = (labels[y:y + h, x:x + w] == j + 1).astype(np.uint8) * 255
        rows.append(hog_features(patch, w, h, unit))
    return np.asarray(rows, np.float32).reshape(-1, 391)


def rotation_log_likelihood(features: np.ndarray) -> np.ndarray:
    p = weights()
    x = features.astype(np.float32)
    x -= p["mean"]
    x /= p["scale"]
    z = x @ p["coef"].T + p["intercept"]
    z -= z.max(axis=1, keepdims=True)
    prob = np.exp(z)
    prob /= prob.sum(axis=1, keepdims=True)
    return np.log(np.clip(prob, MIN_PROBABILITY, 1)).sum(axis=0)


def character_vote(im: np.ndarray, side: int) -> tuple[np.ndarray, int]:
    features = character_features(*character_components(im, side))
    if len(features) == 0:
        return np.zeros(4), 0
    return rotation_log_likelihood(features), len(features)
