"""Scan corrections: geometry, orientation, safe fallback; no model or dataset required."""

import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from bbl.preprocess import apply_pipeline, scan
from bbl.preprocess.synthetic import create_demo_page
from scripts import scan_demo


@pytest.fixture(scope="module")
def photo():
    page = create_demo_page()
    source = np.float32([[0, 0], [649, 0], [649, 899], [0, 899]])
    corners = np.float32([[80, 60], [705, 105], [750, 1000], [35, 1020]])
    matrix = cv2.getPerspectiveTransform(source, corners)
    image = cv2.warpPerspective(page, matrix, (800, 1080), borderValue=(40, 55, 65))
    return image, corners


def test_embedded_mathematical_checks(tmp_path):
    assert scan_demo.self_test(tmp_path) == 0
    assert (tmp_path / "self_test.json").exists()


def test_detected_corners_and_homography(photo):
    image, expected = photo
    page, _ = scan.detect_page(image)
    assert page["found"], page["reason"]
    corners = np.float32(page["corners"])
    assert np.mean(np.linalg.norm(corners - expected, axis=1)) < 8
    output, matrix = scan.perspective(image, corners, 1800)
    mapped = cv2.perspectiveTransform(corners[None], matrix)[0]
    h, w = output.shape[:2]
    assert np.allclose(mapped, [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], atol=0.01)


@pytest.mark.parametrize(
    "pipeline", ["scan", "scan_ocr", "crop", "rectify", "rectify_a4", "orient", "orient_auto"]
)
def test_unsupported_color_image_is_preserved(pipeline, monkeypatch):
    def unexpected_subprocess(*args, **kwargs):
        raise AssertionError("No external reader is needed on an empty image")

    monkeypatch.setattr(scan.shutil, "which", lambda _: None)
    monkeypatch.setattr(scan.subprocess, "run", unexpected_subprocess)
    image = np.full((96, 150, 3), [190, 215, 240], dtype=np.uint8)
    saved = image.copy()
    output, info = apply_pipeline(image, pipeline)
    assert np.array_equal(output, image)
    assert np.array_equal(image, saved)
    assert "skipped" in info[pipeline]


def test_rgb_api_matches_file_pipeline(photo, tmp_path):
    image, _ = photo
    path = tmp_path / "input.png"
    scan.write(path, image)
    options = SimpleNamespace(
        max_side=1800, rotate=None, orientation="geometry", osd_min_confidence=15.0
    )
    report = scan_demo.process(path, tmp_path / "output", options)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    info = {}
    result = scan.preprocess_rgb(rgb, info, max_side=1800)
    saved = cv2.cvtColor(cv2.imread(str(tmp_path / "output/final_color.png")), cv2.COLOR_BGR2RGB)
    assert np.array_equal(result, saved)
    assert report["page_detection"]["found"]
    assert np.array_equal(rgb, cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    for step in report["stages"]:
        assert (tmp_path / "output" / step["comparison_file"]).exists()
    assert (tmp_path / "output/all_steps.jpg").exists()


def test_geometry_mode_never_calls_an_external_reader(photo, monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("Classical mode must not call Tesseract")

    monkeypatch.setattr(scan.subprocess, "run", forbidden)
    image, _ = photo
    result, info = apply_pipeline(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), "scan")
    assert result.dtype == np.uint8 and result.ndim == 3
    assert info["scan"]["page"]["found"]


def test_ambiguous_text_axis_does_not_guess_a_half_turn(monkeypatch):
    monkeypatch.setattr(scan, "text_direction", lambda *_: dict(used=0, score=0.0, accepted=False, reason="weak"))
    monkeypatch.setattr(
        scan,
        "axis_orientation",
        lambda _: {
            "accepted": True,
            "components": 100,
            "clockwise": 90,
            "reason": "vertical_axis",
            "semantic_direction_resolved": False,
            "method": "component_axis",
        },
    )
    info = scan.reading_orientation(np.full((90, 60, 3), 255, np.uint8), "geometry")
    assert info["clockwise"] == 0
    assert info["possible_clockwise_rotations"] == [90, 270]
    assert not info["semantic_direction_resolved"]


def test_crop_control_uses_the_same_accepted_corners(photo):
    image, _ = photo
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    info = {}
    cropped = scan.crop_rgb(rgb, info)
    assert info["page"]["found"]
    x0, y0, x1, y1 = info["crop_xyxy"]
    assert np.array_equal(cropped, rgb[y0:y1, x0:x1])
    assert cropped.shape[0] < rgb.shape[0] and cropped.shape[1] < rgb.shape[1]


@pytest.mark.parametrize(
    "operation",
    [
        lambda im, mask: scan.bilateral_denoise(im, mask, 6),
        lambda im, mask: scan.adjust_tone(im, mask, gamma=0.8),
        lambda im, mask: scan.adjust_tone(im, mask, clahe=True),
        lambda im, mask: scan.unsharp_luminance(im, mask),
        lambda im, mask: scan.normalize_illumination(im, mask, 0.95),
    ],
)
def test_photometry_preserves_pixels_outside_page_support(operation):
    rng = np.random.default_rng(7)
    image = rng.integers(40, 230, (90, 80, 3), dtype=np.uint8)
    mask = np.zeros(image.shape[:2], bool)
    mask[15:75, 10:70] = True
    output = operation(image, mask)
    assert np.array_equal(output[~mask], image[~mask])


def test_bilateral_reduces_noise_on_flat_paper():
    rng = np.random.default_rng(4)
    reference = np.full((120, 160, 3), 200, np.uint8)
    noisy = scan.u8(reference.astype(float) + rng.normal(0, 8, reference.shape))
    filtered = scan.bilateral_denoise(noisy, np.ones(noisy.shape[:2], bool), 8.0)
    before = np.mean((noisy.astype(float) - reference) ** 2)
    after = np.mean((filtered.astype(float) - reference) ** 2)
    assert after < before * 0.65


@pytest.mark.parametrize("invalid", [np.zeros((40, 40), np.uint8), np.zeros((40, 40, 3), float)])
def test_rgb_api_rejects_invalid_encodings(invalid):
    with pytest.raises(ValueError, match="RGB uint8"):
        scan.preprocess_rgb(invalid)


def test_boundary_patch_preserves_planar_page():
    image = np.full((400, 500, 3), 180, np.uint8)
    t = np.linspace(0, 1, 80)
    contour = np.concatenate(
        [
            np.column_stack([499 * t, 0 * t]),
            np.column_stack([499 + 0 * t, 399 * t]),
            np.column_stack([499 * (1 - t), 399 + 0 * t]),
            np.column_stack([0 * t, 399 * (1 - t)]),
        ]
    )
    result, info, mask = scan.boundary_dewarp(image, image, np.eye(3), contour.tolist())
    assert not info["applied"]
    assert info["reason"] == "approximately_planar_boundary"
    assert mask is None
    assert np.array_equal(result, image)


def test_boundary_patch_follows_known_bowed_top():
    # Analytic curved boundary; vertical intensity ramp reveals remap coordinates.
    height, width = 400, 500
    image = np.repeat(np.arange(height, dtype=np.float32)[:, None], width, axis=1)
    image = np.repeat((image / 2).astype(np.uint8)[..., None], 3, axis=2)
    t = np.linspace(0, 1, 150)
    contour = np.concatenate(
        [
            np.column_stack([499 * t, 399 * 0.20 * t * (1 - t)]),
            np.column_stack([499 + 0 * t, 399 * t]),
            np.column_stack([499 * (1 - t), 399 + 0 * t]),
            np.column_stack([0 * t, 399 * (1 - t)]),
        ]
    )
    result, info, valid = scan.boundary_dewarp(image, image, np.eye(3), contour.tolist())
    assert info["applied"], info
    assert info["minimum_sampled_jacobian"] > 0.35
    assert valid[2:-2, 2:-2].all()
    assert valid.mean() > 0.995
    assert abs(int(result[0, width // 2, 0]) - 10) <= 2
    assert np.array_equal(result[-1], image[-1])


def test_boundary_patch_rejects_unsupported_contour():
    image = np.full((100, 100, 3), 255, np.uint8)
    result, info, mask = scan.boundary_dewarp(image, image, np.eye(3), [[0, 0], [99, 0], [99, 99]])
    assert not info["applied"] and mask is None
    assert np.array_equal(result, image)


def test_illumination_uses_same_global_mapping_for_identical_chart_pixels():
    image = np.full((80, 100, 3), [65, 120, 190], np.uint8)
    image[:40, :50] = [20, 40, 80]
    image[0, 0] = [0, 128, 255]
    mask = np.ones(image.shape[:2], bool)
    output = scan.normalize_illumination(image, mask, 0.95)
    lut = np.rint(255 * (np.arange(256) / 255) ** 0.95).astype(np.uint8)
    assert np.array_equal(output, lut[image])
    assert np.array_equal(output[5, 60], output[70, 10])
    assert output[0, 0, 0] == 0 and output[0, 0, 2] == 255
    assert np.array_equal(scan.normalize_illumination(image, mask, 1.0), image)


def test_exposure_skips_bright_pages_and_unsupported_color_fields():
    for color in ([240, 240, 240], [20, 40, 180]):
        image = np.full((100, 100, 3), color, np.uint8)
        gamma, _ = scan.exposure_gamma(image, np.ones((100, 100), bool))
        assert gamma == 1.0


def test_logged_info_is_compact(photo, monkeypatch):
    monkeypatch.setattr(scan.shutil, "which", lambda _: None)
    image, _ = photo
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    for pipeline in [
        "scan", "crop", "rectify", "rectify_a4", "orient", "orient_auto", "rectify+orient"
    ]:
        _, info = apply_pipeline(rgb, pipeline)
        assert len(json.dumps(info)) < 2000, pipeline


def test_rectify_restores_the_page_rectangle(photo):
    image, corners = photo
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    info = {}
    out = scan.rectify_rgb(rgb, info)
    assert info["aspect"] == "quad"
    # The synthetic page is 650 x 900; the warp must recover roughly that shape.
    assert abs(out.shape[1] / out.shape[0] - 650 / 900) < 0.05
    page = create_demo_page()
    restored = cv2.resize(cv2.cvtColor(out, cv2.COLOR_RGB2BGR), (650, 900))
    assert np.mean(np.abs(restored.astype(float) - page)) < 20


def test_rectify_a4_snaps_sheets_but_not_strips(photo):
    image, _ = photo
    info = {}
    out = scan.rectify_rgb(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), info, aspect="a4")
    assert info["aspect"] == "a4"
    assert abs(out.shape[0] / out.shape[1] - 2 ** 0.5) < 0.01
    strip = np.full((240, 900, 3), 245, np.uint8)
    for y in range(40, 220, 30):
        cv2.putText(strip, "Revenue 2019 2020 2021 total", (30, y), 0, 0.7, (30, 30, 30), 2)
    source = np.float32([[0, 0], [899, 0], [899, 239], [0, 239]])
    quad = np.float32([[60, 80], [930, 120], [920, 380], [50, 330]])
    photo_strip = cv2.warpPerspective(
        strip, cv2.getPerspectiveTransform(source, quad), (1000, 460), borderValue=(40, 55, 65)
    )
    info = {}
    scan.rectify_rgb(cv2.cvtColor(photo_strip, cv2.COLOR_BGR2RGB), info, aspect="a4")
    if info["page"]["found"]:
        assert info["aspect"] == "quad"


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_orientation_undoes_quarter_turns(turn):
    page = create_demo_page()
    rotated, _ = scan.quarter_turn(page, turn)
    result = scan.classical_orientation(rotated)
    assert result["resolved"]
    assert (result["clockwise"] + turn) % 360 == 0
    info = {}
    fixed = scan.orient_rgb(
        cv2.cvtColor(rotated, cv2.COLOR_BGR2RGB), info, orientation_mode="geometry"
    )
    assert np.array_equal(cv2.cvtColor(fixed, cv2.COLOR_RGB2BGR), page)


def test_orientation_abstains_without_text():
    blank = np.full((400, 300, 3), 250, np.uint8)
    cv2.rectangle(blank, (50, 80), (250, 300), (200, 120, 40), -1)
    result = scan.classical_orientation(blank)
    assert not result["resolved"] and result["clockwise"] == 0


def test_orientation_abstains_when_text_axis_evidence_is_ambiguous(monkeypatch):
    weak = dict(used=100, score=0.1, accepted=False, reason="weak_direction_evidence")
    monkeypatch.setattr(scan, "text_direction", lambda _: weak)
    monkeypatch.setattr(scan, "punctuation_votes", lambda _: {"up": 0, "down": 0})
    monkeypatch.setattr(scan, "bar_direction", lambda _: pytest.fail("Ambiguous text axis must abstain"))

    result = scan.classical_orientation(np.full((100, 160, 3), 255, np.uint8))

    assert not result["resolved"] and result["clockwise"] == 0
    assert result["reason"] == "ambiguous_orientation_axis"


def test_orientation_uses_accepted_text_axis_hint(monkeypatch):
    strong = dict(used=100, score=0.5, accepted=True, reason="upright")
    monkeypatch.setattr(scan, "axis_orientation", lambda _: {"accepted": True, "clockwise": 90})
    monkeypatch.setattr(scan, "text_direction", lambda _: strong)
    monkeypatch.setattr(scan, "punctuation_votes", lambda _: {"up": 0, "down": 0})

    result = scan.classical_orientation(np.full((100, 160, 3), 255, np.uint8))

    assert result["resolved"] and result["clockwise"] == 90
    assert result["axis_hint_used"]


def test_orient_rgb_uses_auto_orientation_when_requested(monkeypatch):
    monkeypatch.setattr(
        scan,
        "reading_orientation",
        lambda *_args, **_kwargs: {
            "clockwise": 90,
            "reason": "readability_margin_accepted",
            "method": "tesseract_four_rotation_readability",
            "semantic_direction_resolved": True,
            "axis": {"clockwise": 90},
        },
    )
    image = np.full((40, 80, 3), 255, np.uint8)
    info = {}

    result = scan.orient_rgb(image, info, orientation_mode="auto")

    assert result.shape[:2] == (80, 40)
    assert info["orientation"]["method"] == "tesseract_four_rotation_readability"


def test_orient_correction_uses_auto_orientation(monkeypatch):
    monkeypatch.setattr(
        scan,
        "reading_orientation",
        lambda *_args, **_kwargs: {
            "clockwise": 90,
            "reason": "readability_margin_accepted",
            "method": "tesseract_four_rotation_readability",
            "semantic_direction_resolved": True,
            "axis": {"clockwise": 90},
        },
    )
    image = np.full((40, 80, 3), 255, np.uint8)

    result, info = apply_pipeline(image, "orient_auto")

    assert result.shape[:2] == (80, 40)
    assert info["orient_auto"]["orientation"]["clockwise"] == 90


def test_text_axis_hint_does_not_resolve_reading_direction(monkeypatch):
    weak = dict(used=100, score=0.1, accepted=False, reason="weak_direction_evidence")
    monkeypatch.setattr(scan, "axis_orientation", lambda _: {"accepted": True, "clockwise": 90})
    monkeypatch.setattr(scan, "text_direction", lambda _: weak)
    monkeypatch.setattr(scan, "punctuation_votes", lambda _: {"up": 0, "down": 0})
    monkeypatch.setattr(scan, "bar_direction", lambda _: {"accepted": False, "score": 0.0})

    result = scan.classical_orientation(np.full((100, 160, 3), 255, np.uint8))

    assert not result["resolved"] and result["clockwise"] == 0
    assert result["axis_hint_used"]


def test_direction_score_flips_with_a_half_turn():
    page = create_demo_page()
    up = scan.text_direction(page)["score"]
    down = scan.text_direction(scan.quarter_turn(page, 180)[0])["score"]
    assert up > 0.2 and abs(up + down) < 0.05


def decimal_table():
    table = np.full((520, 760, 3), 250, np.uint8)
    rng = np.random.default_rng(0)
    for y in range(60, 500, 44):
        row = "   ".join(f"{v:.2f}" for v in rng.uniform(0, 900, 4))
        cv2.putText(table, row, (30, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (20, 20, 20), 2, cv2.LINE_AA)
    return table


def test_punctuation_votes_flip_with_a_half_turn():
    table = decimal_table()
    up = scan.punctuation_votes(table)
    down = scan.punctuation_votes(scan.quarter_turn(table, 180)[0])
    assert up["up"] >= 20 and up["down"] == 0
    assert down == {"up": up["down"], "down": up["up"]}


def test_punctuation_needs_four_agreeing_votes():
    assert not scan.punctuation_decides({"up": 3, "down": 0})
    assert scan.punctuation_decides({"up": 4, "down": 0})


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
def test_punctuation_decides_when_glyphs_abstain(turn, monkeypatch):
    weak = dict(used=0, score=0.0, accepted=False, reason="weak_direction_evidence")
    monkeypatch.setattr(scan, "text_direction", lambda im: weak)
    result = scan.classical_orientation(scan.quarter_turn(decimal_table(), turn)[0])
    assert result["cue"] == "punctuation"
    assert (result["clockwise"] + turn) % 360 == 0


def bar_chart():
    chart = np.full((500, 700, 3), 250, np.uint8)
    for k, height in enumerate([120, 260, 190, 340, 80, 300]):
        cv2.rectangle(chart, (60 + k * 100, 440 - height), (120 + k * 100, 440), (200, 120, 30), -1)
    return chart


def test_bar_direction_flips_with_a_half_turn():
    up = scan.bar_direction(bar_chart())
    down = scan.bar_direction(scan.quarter_turn(bar_chart(), 180)[0])
    assert up["accepted"] and up["score"] > 0.5 and up["bars"] == 6
    assert down["accepted"] and down["score"] < -0.5


def test_bars_decide_when_text_is_missing():
    result = scan.classical_orientation(scan.quarter_turn(bar_chart(), 180)[0])
    assert result["cue"] == "bars" and result["clockwise"] == 180
    assert scan.classical_orientation(bar_chart())["clockwise"] == 0


def test_corrections_chain_in_order(photo):
    image, _ = photo
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    turned, _ = scan.quarter_turn(rgb, 90)
    out, info = apply_pipeline(turned, "rectify+orient")
    assert set(info) == {"rectify", "orient"}
    assert info["rectify"]["page"]["found"]
    assert info["orient"]["orientation"]["clockwise"] == 270
    assert out.shape[0] > out.shape[1]  # portrait page upright again


def test_corner_only_skips_mask_without_changing_warp(photo, monkeypatch):
    image, _ = photo
    page, _ = scan.detect_page(image)
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    expected, _ = scan.perspective(rgb, page["corners"], max(rgb.shape[:2]))

    def unused(*args, **kwargs):
        pytest.fail("Corner-only processing must not run GrabCut")

    monkeypatch.setattr(cv2, "grabCut", unused)
    info = {}
    assert np.array_equal(scan.rectify_rgb(rgb, info), expected)
    assert info["page"] == scan.page_summary(page)


@pytest.mark.parametrize("blank", [False, True])
def test_compact_scan_matches_full_report(photo, blank):
    image, _ = photo
    rgb = np.full_like(image, 200) if blank else cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    original = rgb.copy()
    full, compact = {}, {}
    expected = scan.preprocess_rgb(rgb, full, full_report=True, orientation="geometry")
    actual = scan.preprocess_rgb(rgb, compact, orientation="geometry")
    assert np.array_equal(actual, expected)
    assert np.array_equal(original, rgb)
    assert "output_metrics" in full
    for key, value in scan._compact_scan_report(full).items():
        assert compact[key] == value
