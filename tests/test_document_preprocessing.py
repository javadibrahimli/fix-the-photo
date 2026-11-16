"""Geometry, safe fallback and RGB compatibility; no model or dataset required."""

from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from bbl.preprocess import apply_pipeline
from src import document_preprocessing as scan


@pytest.fixture(scope="module")
def photo():
    page = scan.create_demo_page()
    source = np.float32([[0, 0], [649, 0], [649, 899], [0, 899]])
    corners = np.float32([[80, 60], [705, 105], [750, 1000], [35, 1020]])
    matrix = cv2.getPerspectiveTransform(source, corners)
    image = cv2.warpPerspective(page, matrix, (800, 1080), borderValue=(40, 55, 65))
    return image, corners


def test_embedded_mathematical_checks(tmp_path):
    assert scan.self_test(tmp_path) == 0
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


@pytest.mark.parametrize("pipeline", ["scan", "scan_crop", "scan_reading"])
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
    report = scan.process(path, tmp_path / "output", options)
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
    assert info["scan"]["page_detection"]["found"]


def test_ambiguous_text_axis_does_not_guess_a_half_turn(monkeypatch):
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
    assert info["page_detection"]["found"]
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


@pytest.mark.parametrize(
    "names",
    [
        ["ChartQA-test_human-1-0.jpg"],
        [f"ChartQA-test_human-1-{i}.jpg" for i in range(10)],
        [f"ChartQA-test_human-1-{i}.jpg" for i in range(0, 18, 2)] + ["unrelated.jpg"],
    ],
)
def test_gallery_rejects_any_selection_except_the_ten_preview_photos(tmp_path, names):
    source = tmp_path / "source"
    source.mkdir()
    for name in names:
        (source / name).write_bytes(b"selection must be checked before decoding")
    output = tmp_path / "output"
    assets = tmp_path / "assets"
    with pytest.raises(ValueError, match="Expected the ten"):
        scan.generate_examples(output, assets=assets, source=source, orientation="geometry")
    assert not output.exists()
    assert not assets.exists()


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
