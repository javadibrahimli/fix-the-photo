from __future__ import annotations

import math
from pathlib import Path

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


def rotate_expand(im: np.ndarray, angle: float) -> tuple[np.ndarray, np.ndarray]:
    h, w = im.shape[:2]
    m = cv2.getRotationMatrix2D(((w - 1) / 2, (h - 1) / 2), angle, 1)
    c, s = abs(m[0, 0]), abs(m[0, 1])
    nw, nh = math.ceil(w * c + h * s), math.ceil(h * c + w * s)
    m[:, 2] += [(nw - w) / 2, (nh - h) / 2]
    return cv2.warpAffine(
        im, m, (nw, nh), flags=cv2.INTER_CUBIC, borderValue=(255, 255, 255)
    ), np.vstack([m, [0, 0, 1]])


def sauvola(gray: np.ndarray, window: int = 41, k: float = 0.2) -> tuple[np.ndarray, int]:
    window = max(3, min(window, min(gray.shape) // 2 * 2 - 1)) | 1
    f = gray.astype(np.float32)
    mean = cv2.boxFilter(f, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    square = cv2.boxFilter(f * f, -1, (window, window), borderType=cv2.BORDER_REFLECT)
    std = np.sqrt(np.maximum(square - mean * mean, 0))
    threshold = mean * (1 + k * (std / 128.0 - 1))
    return np.where(f > threshold, 255, 0).astype(np.uint8), window


def as_rgb(image: np.ndarray) -> np.ndarray:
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
