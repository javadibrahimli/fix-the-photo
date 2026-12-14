# optional PP-LCNet document orientation votes (AI backup); no network access at inference

import hashlib
import os
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

MODEL = Path(os.environ.get("BBL_ORIENTATION_MODEL", Path.home() / ".cache" / "bbl" / "pp_lcnet_doc_ori.onnx"))
URL = (
    "https://huggingface.co/PaddlePaddle/PP-LCNet_x1_0_doc_ori_onnx/resolve/"
    "7330ab7039123e46af2dc03154b9969aa412c61d/inference.onnx"
)
SHA256 = "af9a0a4f317ff0709ce752067807f819cb15d883f8ecad89f28df1c6ee2d9c92"
SIDE = 224
MEAN = np.float32([0.485, 0.456, 0.406])
STD = np.float32([0.229, 0.224, 0.225])


@lru_cache(maxsize=1)
def _session(path: Path):
    import onnxruntime as ort

    model = path.read_bytes()
    if hashlib.sha256(model).hexdigest() != SHA256:
        raise ValueError("Invalid orientation model. Run scripts/get_orientation_model.py")
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    return ort.InferenceSession(model, opts, providers=["CPUExecutionProvider"])


def _classify(net, crops):
    batch = (np.float32(crops) / 255 - MEAN) / STD
    probs = net.run(None, {net.get_inputs()[0].name: batch.transpose(0, 3, 1, 2)})[0]
    if probs.shape != (len(crops), 4) or not np.isfinite(probs).all():
        raise ValueError("Invalid PP-LCNet orientation scores")
    return probs


def _local_views(rgb):
    h, w = rgb.shape[:2]
    side = max(1, round(0.35 * min(h, w)))
    return [
        cv2.resize(rgb[y : y + side, x : x + side], (SIDE, SIDE))
        for y in np.linspace(0, h - side, 3, dtype=int)
        for x in np.linspace(0, w - side, 3, dtype=int)
    ]


def _global_views(rgb):
    h, w = rgb.shape[:2]
    # Match short-side resize + center crop without expanding extreme panoramas.
    scale = 256 / min(h, w)
    if max(h, w) * scale > 2048:
        side = min(h, w)
        y, x = (h - side) // 2, (w - side) // 2
        image = rgb[y : y + side, x : x + side]
    else:
        image = rgb
    resized = cv2.resize(image, None, fx=scale, fy=scale)
    y, x = [(d - SIDE) // 2 for d in resized.shape[:2]]
    center = resized[y : y + SIDE, x : x + SIDE]
    whole = cv2.resize(rgb, (SIDE, SIDE))
    return [np.rot90(view, k) for view in (center, whole) for k in range(4)]


def _decision(index, method, score):
    # Network classes describe clockwise input rotation, not the corrective turn.
    return dict(clockwise=(-90 * int(index)) % 360, method=method, score=round(float(score), 4))


def document_rotation(rgb: np.ndarray) -> dict | None:
    if not MODEL.is_file():
        return None
    try:
        net = _session(MODEL)
    except ImportError as error:
        # the model is installed but its runtime does not load: stop instead of silently skipping the backup
        raise RuntimeError("onnxruntime does not load; install it, and on Windows import it before pandas") from error
    # Keep fine print legible in dense tables. Require spatial consensus.
    local = _classify(net, _local_views(rgb))
    mean = local.mean(axis=0)
    best = mean.argmax()
    if mean[best] >= 0.65 and (local.argmax(axis=1) == best).sum() >= 6:
        return _decision(best, "lcnet_tiles", mean[best])

    # In sparse layouts use context. Undo each CCW probe rotation before voting.
    scores = _classify(net, _global_views(rgb))
    aligned = np.array([np.roll(p, k) for k, p in enumerate(scores)])
    center, whole = aligned.reshape(2, 4, 4).mean(axis=1)
    best = center.argmax()
    confidence = min(center[best], whole[best])
    if whole.argmax() == best and confidence >= 0.60:
        return _decision(best, "lcnet_page", confidence)
    return None
