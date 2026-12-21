"""Convert the two upstream classifiers without relying on NPZ file ordering."""
import argparse
from pathlib import Path
import numpy as np

parser = argparse.ArgumentParser()
parser.add_argument("repository", type=Path, help="fix-the-photo main at 2326c90")
repo = parser.parse_args().repository
out = Path(__file__).resolve().parents[1] / "app/src/main/assets/orientation"
for name, keys, count in [
    ("charshape", ["mean", "scale", "coef", "intercept"], 2350),
    ("fusion", ["axis_coef", "axis_intercept", "dir_coef", "dir_intercept"], 18),
]:
    with np.load(repo / f"bbl/preprocess/orientation/models/{name}.npz", allow_pickle=False) as model:
        flat = np.concatenate([model[key].ravel() for key in keys]).astype("<f8")
    assert flat.size == count and np.isfinite(flat).all()
    flat.tofile(out / f"{name}.f64")
