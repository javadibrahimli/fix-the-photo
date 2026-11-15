"""Image corrections applied before the frozen VLM.

Every correction is a function `np.ndarray (H, W, 3, uint8, RGB) -> np.ndarray`
registered under a short name. A pipeline is a "+"-joined list of names, e.g.
"rotate+rectify+illum". Corrections that cannot act on an image (e.g. no page
quadrilateral found) must return the input unchanged and may report why via
`info`, which is logged per image.
"""
from typing import Callable, Dict

import numpy as np

Correction = Callable[[np.ndarray, dict], np.ndarray]
REGISTRY: Dict[str, Correction] = {}


def register(name: str):
    def deco(fn: Correction) -> Correction:
        if name in REGISTRY:
            raise ValueError(f"duplicate correction {name}")
        REGISTRY[name] = fn
        return fn
    return deco


@register("identity")
def identity(img: np.ndarray, info: dict) -> np.ndarray:
    return img


def apply_pipeline(img: np.ndarray, pipeline: str) -> tuple[np.ndarray, dict]:
    info: dict = {}
    for name in pipeline.split("+"):
        step: dict = {}
        img = REGISTRY[name](img, step)
        if step:
            info[name] = step
    return img, info

# Register document corrections without importing OpenCV until a correction runs.
from . import document_scan  # noqa: E402,F401
