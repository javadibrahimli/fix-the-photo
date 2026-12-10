import numpy as np
import pytest

from bbl.preprocess import apply_pipeline, page_ai
from bbl.preprocess.synthetic import create_demo_page


def test_heatmap_peak_finds_the_blob_centre():
    yy, xx = np.mgrid[0:128, 0:128]
    heat = np.exp(-((xx - 40) ** 2 + (yy - 90) ** 2) / 30.0).astype(np.float32)
    x, y = page_ai.heatmap_peak(heat, 512, 512)
    assert abs(x - 160) < 6 and abs(y - 360) < 6


def test_empty_heatmap_gives_no_corner():
    assert page_ai.heatmap_peak(np.zeros((128, 128), np.float32), 256, 256) is None


def test_classical_page_is_used_before_the_model(monkeypatch):
    monkeypatch.setattr(page_ai, "docaligner_corners", lambda *_: pytest.fail("model must not run when a page is found"))
    page = create_demo_page()[..., ::-1].copy()
    framed = np.full((1100, 900, 3), 40, np.uint8)
    framed[100:1000, 125:775] = page
    _, info = apply_pipeline(framed, "rectify_ai")
    assert info["rectify_ai"]["page"]["found"]


def test_orientation_backup_only_acts_when_not_confident(monkeypatch):
    from bbl.preprocess.orientation import fusion

    page = create_demo_page()[..., ::-1].copy()
    monkeypatch.setattr(fusion, "tesseract_rotation", lambda *_: pytest.fail("backup must not run when confident"))
    _, info = apply_pipeline(page, "orient_ai")
    assert info["orient_ai"]["orientation"]["confident"]

    monkeypatch.setattr(fusion, "estimate_rotation", lambda *_: dict(clockwise=0, confident=False, probability=0.4, view="page", characters=0))
    monkeypatch.setattr(fusion, "tesseract_rotation", lambda *_: (180, "tesseract_four_rotation_readability"))
    out, info = apply_pipeline(page, "orient_ai")
    assert info["orient_ai"]["orientation"]["clockwise"] == 180
    assert info["orient_ai"]["orientation"]["fallback"] == "tesseract_four_rotation_readability"
    assert (out == page[::-1, ::-1]).all()
