import cv2
import numpy as np
import pytest

from bbl.preprocess.boundary import contrast_page, localize_edges
from bbl.preprocess.orientation import fusion


def test_refine_true_sides_and_ignore_print():
    photo = np.full((600, 800, 3), 70, np.uint8)
    gt = np.float32([[90, 102], [700, 90], [687, 510], [100, 490]])
    cv2.fillConvexPoly(photo, np.int32(gt), (240, 240, 240))
    cv2.rectangle(photo, (140, 145), (660, 460), (5, 5, 5), 3)
    refined, n = localize_edges(photo, gt + [3, -3])
    assert n == 4
    assert np.linalg.norm(refined - gt, axis=1).max() < 1.5


def test_weak_edges_are_left_alone():
    photo = np.full((600, 800, 3), 210, np.uint8)
    gt = np.float32([[90, 102], [700, 90], [687, 510], [100, 490]])
    cv2.line(photo, (90, 102), (140, 101), (0, 0, 0), 3)
    refined, n = localize_edges(photo, gt)
    assert n == 0
    np.testing.assert_array_equal(refined, gt)
    assert contrast_page(photo, photo[..., 0]) is None


def test_low_contrast_recovery():
    gray = np.full((500, 600), 190, np.uint8)
    gt = np.float32([[90, 60], [490, 75], [510, 428], [80, 430]])
    cv2.fillConvexPoly(gray, np.int32(gt), 225)
    gray -= np.uint8(np.linspace(0, 55, gray.shape[1]))
    recovered = contrast_page(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), gray)
    assert recovered is not None
    assert np.linalg.norm(recovered - gt, axis=1).max() < 2


@pytest.mark.parametrize("needed", [0, 90, 180, 270])
def test_second_view_corrects_for_its_own_rotation(monkeypatch, needed):
    rotated = (needed - 90) % 360
    monkeypatch.setattr(fusion, "_view_evidence", lambda *_: {"n_votes": 100})
    monkeypatch.setattr(fusion, "rotation_probabilities", lambda _: {rotated: 1.0})
    result = fusion._second_view(np.ones((100, 200, 3), np.uint8), {"kind": "page", "side": 1300})
    assert result == {needed: 1.0}


def test_disagreement_abstains(monkeypatch):
    monkeypatch.setattr(fusion, "_view_evidence", lambda *_: {"n_votes": 100})
    monkeypatch.setattr(fusion, "rotation_probabilities", lambda _: {0: 0.3, 90: 0.7})
    monkeypatch.setattr(fusion, "_second_view", lambda *_: {0: 0.8, 90: 0.2})
    r = fusion.estimate_rotation(np.zeros((100, 200, 3), np.uint8), True)
    assert r["rechecked"] and not r["confident"] and r["clockwise"] == 0


def test_report_accounts_for_rotation_in_rectification():
    from scripts.summarize_geometry import need_after_rectify

    # The longer upper edge slopes more than 45 degrees, but the
    # homography takes the document's top left to the output top left.
    q = [[100, 0], [170, 95], [90, 175], [20, 90]]
    label = {"rotation_cw": "270.0", "content_quad": str(q)}
    assert need_after_rectify([], label) == 270
    assert need_after_rectify(q, label) == 0


def test_ocr_override_to_upright_is_a_resolved_decision(monkeypatch):
    monkeypatch.setattr(
        fusion, "estimate_rotation", lambda *_: dict(clockwise=90, confident=True, probability=0.65)
    )
    monkeypatch.setattr(fusion, "tesseract_rotation", lambda *_: (0, "tesseract_osd"))
    image = np.full((50, 80, 3), 255, np.uint8)
    info = {}
    assert np.array_equal(fusion.orient_rgb(image, info, ai_fallback=True), image)
    assert info["skipped"] == "upright"
    assert info["orientation"]["classical_probability"] == 0.65


def test_strong_native_decision_needs_no_second_view(monkeypatch):
    monkeypatch.setattr(fusion, "_view_evidence", lambda *_: {"n_votes": 100})
    monkeypatch.setattr(fusion, "rotation_probabilities", lambda _: {0: 0.25, 90: 0.75})
    monkeypatch.setattr(fusion, "_second_view", lambda *_: pytest.fail("unexpected second view"))
    result = fusion.estimate_rotation(np.zeros((100, 200, 3), np.uint8), True)
    assert result["clockwise"] == 90 and not result["rechecked"]
