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
        step: dict = {"_earlier": info}
        img = REGISTRY[name](img, step)
        step.pop("_earlier", None)
        if step:
            info[name] = step
    return img, info

from . import pipelines  # noqa: E402,F401
