from pathlib import Path

import numpy as np
import pytest

from bbl.preprocess import apply_pipeline
from bbl.preprocess.orientation import document, fusion
from bbl.preprocess.synthetic import create_demo_page


@pytest.fixture
def fake_model(monkeypatch):
    monkeypatch.setattr(document, "MODEL", Path(__file__))
    monkeypatch.setattr(document, "_session", lambda _: object())
    return np.zeros((280, 380, 3), np.uint8)


@pytest.mark.parametrize("index", range(4))
def test_local_turn_is_inverse_of_label(monkeypatch, fake_model, index):
    def predict(_, crops):
        assert len(crops) == 9
        assert all(c.shape == (224, 224, 3) for c in crops)
        return np.eye(4)[[index] * 7 + [(index + 1) % 4] * 2]

    monkeypatch.setattr(document, "_classify", predict)
    result = document.document_rotation(fake_model)
    assert result["method"] == "lcnet_tiles"
    assert result["clockwise"] == (-90 * index) % 360


@pytest.mark.parametrize("label", range(4))
def test_global_coordinates_and_conflict(monkeypatch, fake_model, label):
    for other in (label, (label + 1) % 4):

        def predict(_, crops):
            if len(crops) == 9:
                return np.full((9, 4), 0.25)
            return np.eye(4)[[(i - k) % 4 for i in (label, other) for k in range(4)]]

        monkeypatch.setattr(document, "_classify", predict)
        result = document.document_rotation(fake_model)
        if other == label:
            assert result["clockwise"] == (-90 * label) % 360
            assert result["method"] == "lcnet_page"
        else:
            assert result is None


def test_missing_model_falls_back_to_tesseract(monkeypatch, tmp_path):
    monkeypatch.setattr(document, "MODEL", tmp_path / "missing.onnx")
    monkeypatch.setattr(
        fusion, "estimate_rotation", lambda *_: dict(clockwise=0, confident=False, probability=0.4, characters=90)
    )
    monkeypatch.setattr(fusion, "tesseract_rotation", lambda _: (180, "tesseract_osd"))
    image = create_demo_page()
    out, meta = apply_pipeline(image, "orient_ensemble")
    assert meta["orient_ensemble"]["orientation"]["fallback"] == "tesseract_osd"
    np.testing.assert_array_equal(out, image[::-1, ::-1])


def test_model_only_when_needed(monkeypatch):
    image = create_demo_page()

    def fail(*args):
        pytest.fail("unnecessary inference")

    monkeypatch.setattr(document, "document_rotation", fail)
    monkeypatch.setattr(fusion, "tesseract_rotation", fail)
    monkeypatch.setattr(
        fusion, "estimate_rotation", lambda *_: dict(clockwise=0, confident=True, probability=0.97, characters=90)
    )
    out, _ = apply_pipeline(image, "orient_ensemble")
    np.testing.assert_array_equal(out, image)


def test_photo_without_a_page_needs_stronger_evidence(monkeypatch):
    image = create_demo_page()
    monkeypatch.setattr(
        fusion, "estimate_rotation", lambda *_: dict(clockwise=90, confident=True, probability=0.92, characters=90)
    )
    monkeypatch.setattr(document, "document_rotation", lambda _: dict(clockwise=270, method="lcnet_page", score=0.85))
    out, info = apply_pipeline(image, "orient_ensemble")
    np.testing.assert_array_equal(out, np.rot90(image))
    assert info["orient_ensemble"]["orientation"]["fallback"] == "lcnet_page"
    out = fusion.orient_rgb(image, page_found=True, ai_fallback=True, ensemble=True)
    np.testing.assert_array_equal(out, np.rot90(image, -1))


@pytest.mark.parametrize("turn", range(4))
def test_real_network_on_synthetic_page(turn):
    if not document.MODEL.exists():
        pytest.skip("optional orientation model unavailable")
    pytest.importorskip("onnxruntime", exc_type=ImportError)
    page = create_demo_page()[..., ::-1]
    result = document.document_rotation(np.rot90(page, turn))
    assert result and result["clockwise"] == 90 * turn
