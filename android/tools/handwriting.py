"""Replay the handwriting orientation benchmark on the bundled ONNX model.

Usage: python tools/handwriting.py /path/to/test-00000-of-00001.parquet > turns.csv
Dependencies: onnxruntime, numpy, opencv-python-headless 4.12, pillow, pyarrow.
"""

import hashlib
import io
from pathlib import Path
import sys

import cv2
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageOps
import pyarrow.parquet as pq

MODEL = Path(__file__).resolve().parents[1] / "app/src/main/assets/orientation/doc.onnx"


def classify(net, views):
    x = (
        np.asarray(views, np.float32) / 255 - np.float32([0.485, 0.456, 0.406])
    ) / np.float32([0.229, 0.224, 0.225])
    return net.run(None, {net.get_inputs()[0].name: x.transpose(0, 3, 1, 2)})[0]


def correction(net, a):
    h, w = a.shape[:2]
    d = min(h, w)
    scale = 256 / d
    square = cv2.resize(a, (224, 224))
    if np.ptp(cv2.cvtColor(square, cv2.COLOR_RGB2GRAY)) < 12:
        return -1
    if max(h, w) * scale > 2048:
        base = a[(h - d) // 2 : (h - d) // 2 + d, (w - d) // 2 : (w - d) // 2 + d]
    else:
        base = a
    large = cv2.resize(base, None, fx=scale, fy=scale)
    y, x = [(n - 224) // 2 for n in large.shape[:2]]
    crops = [large[y : y + 224, x : x + 224], square]
    scores = classify(net, [np.rot90(c, k) for c in crops for k in range(4)])
    center, page = (
        np.array([np.roll(row, i) for i, row in enumerate(scores)], float)
        .reshape(2, 4, 4)
        .mean(1)
    )
    whole = (center + page) / 2
    top = whole.argmax()
    if min(center[top], page[top]) >= 0.70:
        return int(-90 * top % 360)
    s = max(1, round(0.35 * d))
    tiles = [
        cv2.resize(a[y : y + s, x : x + s], (224, 224))
        for y in np.linspace(0, h - s, 3, dtype=int)
        for x in np.linspace(0, w - s, 3, dtype=int)
    ]
    local = classify(net, tiles + [np.rot90(c, 2) for c in tiles]).astype(float)
    local = (local[:9] + np.roll(local[9:], 2, axis=1)).mean(0) / 2
    region = local.argmax()
    mix = (whole + local) / 2
    best = mix.argmax()
    if local[region] >= 0.62 and whole[top] < 0.70:
        return int(-90 * region % 360)
    if (
        mix[best] >= 0.48
        and mix[best] - sorted(mix)[-2] >= 0.20
        and min(local[best], whole[best]) >= 0.28
    ):
        return int(-90 * best % 360)
    return -1


def main(path):
    expected = "0394cdaad9ef1254c752dd5a0c016784041af3c58d29ee537a8869b6c8e48922"
    with open(path, "rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != expected:
            raise ValueError("Expected the pinned GNHK test parquet")
    opt = ort.SessionOptions()
    opt.intra_op_num_threads = 1
    cv2.setNumThreads(2)
    net = ort.InferenceSession(
        MODEL.read_bytes(), opt, providers=["CPUExecutionProvider"]
    )
    print("page,required,decision")
    batches = pq.ParquetFile(path).iter_batches(4, columns=["image"])
    for i, row in enumerate(r for b in batches for r in b[0]):
        image = ImageOps.exif_transpose(
            Image.open(io.BytesIO(row.as_py()["bytes"]))
        ).convert("RGB")
        image.thumbnail((1500, 1500))
        for angle in [0, 180, 90, 270]:
            photo = np.ascontiguousarray(np.rot90(np.asarray(image), angle // 90))
            print(i, angle, correction(net, photo), sep=",")


if __name__ == "__main__":
    main(sys.argv[1])
