import numpy as np
import pytest
from bbl.preprocess import apply_pipeline, single_photo as single


def test_readability_margin_and_minimum():
    assert single._choose([(3, 1), (35, 5), (2, 1), (12, 3)], 180) == 90
    assert single._choose([(3, 1), (35, 5), (20, 4), (12, 3)], 180) == 180
    assert single._choose([(0, 0), (20, 3), (0, 0), (0, 0)], 270) == 270


def test_readability_fallback(monkeypatch):
    rgb = np.full((160, 180, 3), 255, np.uint8)

    def missing(_):
        raise FileNotFoundError

    monkeypatch.setattr(single, "_score", missing)
    base = dict(confident=True, clockwise=90, probability=0.65)
    assert single.readable(rgb, base, False) == (90, "ocr_unavailable")
    base["probability"] = 0.99
    assert single.readable(rgb, base, False) == (90, "confident")


def test_monotonic():
    p = np.arange(80, 380, 60)[:, None] + 6 * np.linspace(-1, 1, 17) ** 2
    grid = single._deformation(p, 440)
    assert np.all(grid[[0, -1]] == 0)
    assert np.max(abs(np.diff(grid, axis=0))) <= 0.181
    assert single._deformation(p[:3], 440) is None
    assert single._deformation(10 * p, 440) is None


def test_bar_curvature_rejects_straight_and_sparse():
    image = np.full((500, 400, 3), 255, np.uint8)
    for count, bend, expected in [(7, 36, False), (14, 0, False), (14, 36, True)]:
        image[:] = 255
        for i in range(count):
            x = int(40 + bend * ((i - 6) / 7) ** 2)
            image[20 + 30 * i : 36 + 30 * i, x : x + 160] = [10, 50, 150]
        assert single._bent_bar_risk(image) == expected


@pytest.mark.parametrize("angle", [0, 90, 180, 270])
def test_fused_rotation(angle):
    raw = np.arange(120, dtype=np.uint8).reshape(10, 12)
    q = np.float32([[0, 0], [11, 0], [11, 9], [0, 9]])
    expected = np.rot90(raw, -angle // 90)
    grid = np.zeros((len(expected), 17), np.float32)
    out = single._fused_sample(raw, q, angle, expected.shape, grid)
    assert np.array_equal(out, expected)


def test_grid_is_not_a_bar_chart():
    image = np.full((500, 400, 3), 255, np.uint8)
    for i in range(14):
        x = int(40 + 36 * ((i - 6) / 7) ** 2)
        image[20 + 30 * i : 24 + 30 * i, x : x + 160] = [10, 50, 150]
    assert not single._bent_bar_risk(image)


def test_wide_threshold(monkeypatch):
    image = np.full((240, 300, 3), 255, np.uint8)
    scores = iter([(2, 1), (0, 0), (40, 6), (2, 1)])
    monkeypatch.setattr(single, "_score", lambda x: next(scores))
    base = dict(confident=True, clockwise=0, probability=0.82)
    assert single.readable(image, base, True, 0.75) == (0, "confident")
    assert single.readable(image, base, True, 0.90) == (180, "readability")


def test_keep_orientation_on_fold(monkeypatch):
    monkeypatch.setattr(single, "_fold_overflow", lambda *args: True)
    raw = np.arange(300 * 400 * 3, dtype=np.uint8).reshape(300, 400, 3)
    page = dict(
        found=True,
        method="clipped_hough_frame",
        corners=[[10, 10], [360, 10], [360, 240], [10, 240]],
    )
    info = {}
    out = single.finish_photo(raw, raw, page, dict(confident=True, clockwise=90), info)
    assert np.array_equal(out, np.rot90(raw, -1))
    assert info["veto"] == "fold"


def test_no_mesh_on_screen():
    im = np.zeros((340, 450, 3), np.uint8)
    assert (
        single.finish_photo(im, im, dict(found=True, method="screen_window"), {}, {})
        is im
    )


@pytest.mark.parametrize(
    "scores,change",
    [
        ([(50, 10), (46, 11)], False),
        ([(50, 10), (55, 10)], False),
        ([(50, 10), (52, 11)], True),
    ],
)
def test_mesh_needs_ocr_support(monkeypatch, scores, change):
    im = np.full((420, 600, 3), 255, np.uint8)
    x = np.arange(600)
    for y in range(60, 380, 60):
        for j in range(3):
            im[y + j + np.rint(6 * (2 * x / 599 - 1) ** 2).astype(int), x] = 0
    q = np.float32([[0, 0], [599, 0], [599, 419], [0, 419]])
    it = iter(scores)
    monkeypatch.setattr(single, "_score", lambda x: next(it))
    out = single._supported_mesh(im, q, 0, im, {})
    assert (out is not im) == change


def test_registered_pipeline_keeps_blank_rgb_and_serializable_metadata(monkeypatch):
    import json

    monkeypatch.setattr(single, "_score", lambda image: (0, 0))
    image = np.full((460, 640, 3), 230, np.uint8)
    image.setflags(write=False)
    output, info = apply_pipeline(image, "single_photo")
    assert np.array_equal(output, image)
    assert output.dtype == np.uint8
    assert info["single_photo"]["orientation"]["clockwise"] == 0
    json.dumps(info, allow_nan=False)


def test_edge_protection_requires_print_outside():
    image = np.full((840, 840, 3), 230, np.uint8)
    quad = np.float32([[120, 120], [720, 120], [720, 720], [120, 720]])
    assert np.array_equal(single._protect_edges(image, quad), quad)
    for y in range(180, 680, 20):
        image[y : y + 7, 68:73] = 0
    expanded = single._protect_edges(image, quad)
    assert expanded[0, 0] < 68
    np.testing.assert_allclose(expanded[1:3], quad[1:3])


def test_chart_rule_needs_a_distinct_baseline():
    image = np.full((420, 600, 3), 190, np.uint8)
    for i, height in enumerate([160, 210, 130, 200, 140, 225, 190, 155]):
        x = 70 + i * 60
        image[330 - i * 2 - height : 330 - i * 2, x : x + 30] = (25, 70, 130)
    assert single._bar_baseline_turn(image) == 0
    assert single._bar_baseline_turn(np.rot90(image, 2)) == 180
    assert single._bar_baseline_turn(np.rot90(image)) is None


def test_fold_rule_needs_print_on_similar_paper():
    image = np.full((600, 1000, 3), 100, np.uint8)
    quad = np.float32([[500, 0], [999, 0], [999, 599], [500, 599]])
    assert not single._fold_overflow(image, quad)
    for x in range(160, 490, 20):
        for y in range(80, 550, 35):
            image[y : y + 10, x : x + 6] = 10
    assert single._fold_overflow(image, quad)
