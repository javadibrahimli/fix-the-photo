"""Export the model inputs and actual corrections used in the README."""

import io
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pyarrow.parquet as pq
from PIL import Image, ImageOps

from handwriting import MODEL, correction

OUT = Path(__file__).resolve().parents[2] / "docs/assets/rotation"
# Zero-based row in the GNHK test split and simulated input angle (CCW).
CASES = {133: 180, 43: 90, 139: 270, 109: 0, 142: 180, 34: 180, 143: 90, 50: 270}


def export(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    net = ort.InferenceSession(
        MODEL.read_bytes(), opts, providers=["CPUExecutionProvider"]
    )
    OUT.mkdir(exist_ok=True, parents=True)
    batches = pq.ParquetFile(path).iter_batches(8, columns=["image", "filename"])
    for i, (item, name) in enumerate(
        (pair for batch in batches for pair in zip(*batch.columns))
    ):
        if i not in CASES:
            continue
        image = ImageOps.exif_transpose(
            Image.open(io.BytesIO(item.as_py()["bytes"]))
        ).convert("RGB")
        image.thumbnail((1500, 1500))
        before = np.ascontiguousarray(np.rot90(np.asarray(image), CASES[i] // 90))
        turn = correction(net, before)
        if turn < 0:
            raise ValueError(f"No decision on row {i}")
        after = np.rot90(before, -(turn // 90))
        assert np.array_equal(after, np.asarray(image))
        print(i, name.as_py(), turn)
        for label, array in (("before", before), ("after", after)):
            photo = Image.fromarray(array)
            photo.thumbnail((860, 860))
            photo.save(OUT / f"{i}-{label}.jpg", quality=92, optimize=True, exif=b"")


if __name__ == "__main__":
    export(sys.argv[1])
