import os
from pathlib import Path

import cv2
import numpy as np

# DocAligner (DocsaidLab, Apache-2.0): a neural corner detector, used only when the classical detector finds no page
MODEL = Path(os.environ.get("BBL_DOCALIGNER_MODEL", Path.home() / ".cache" / "bbl" / "docaligner_fastvit_sa24_256.onnx"))
MODEL_URL = "https://drive.usercontent.google.com/download?id=14vUH77v6yGg7zFctUgcT6BzV5Iisg4Dl&export=download&confirm=t"
INPUT_SIDE = 256
HEATMAP_THRESHOLD = 0.3
MIN_AREA_FRACTION = 0.05
_session = None


def session():
    global _session
    if _session is None:
        if not MODEL.exists():
            raise FileNotFoundError(f"DocAligner model not found at {MODEL}; run scripts/get_docaligner.py")
        _session = cv2.dnn.readNetFromONNX(str(MODEL))
    return _session


def heatmap_peak(heat: np.ndarray, h: int, w: int) -> tuple[float, float] | None:
    m = cv2.resize(heat, (w, h), interpolation=cv2.INTER_LINEAR)
    m[m < HEATMAP_THRESHOLD] = 0
    _, mask = cv2.threshold(np.uint8(m * 255), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    contours = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0] if len(c) >= 3]
    if not contours:
        return None
    areas = [cv2.moments(c)["m00"] for c in contours]
    if areas.count(max(areas)) != 1:
        return None
    mom = cv2.moments(contours[int(np.argmax(areas))])
    return mom["m10"] / (mom["m00"] + 1e-5), mom["m01"] / (mom["m00"] + 1e-5)


def docaligner_corners(bgr: np.ndarray) -> np.ndarray | None:
    h, w = bgr.shape[:2]
    x = cv2.resize(bgr, (INPUT_SIDE, INPUT_SIDE), interpolation=cv2.INTER_LINEAR)
    x = x.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    net = session()
    net.setInput(x, "img")
    heat = net.forward("heatmap")[0]
    points = [heatmap_peak(heat[k], h, w) for k in range(4)]
    if any(p is None for p in points):
        return None
    q = np.float32(points)
    if not cv2.isContourConvex(q.reshape(-1, 1, 2)) or cv2.contourArea(q) < MIN_AREA_FRACTION * h * w:
        return None
    return q
