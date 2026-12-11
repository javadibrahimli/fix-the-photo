import cv2
import numpy as np

from bbl.preprocess import geometry
from bbl.preprocess.synthetic import create_demo_page


def test_white_page_on_light_wood_is_found_by_texture():
    rng = np.random.default_rng(0)
    h, w = 1080, 800
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    grain = 14 * np.sin((xx * np.cos(0.35) + yy * np.sin(0.35)) / 2.3 + 3 * np.sin(yy / 41))
    grain += rng.normal(0, 6, (h, w))
    image = np.clip(np.stack([212 + grain, 222 + grain, 232 + grain], -1), 0, 255).astype(np.uint8)
    page = create_demo_page()
    source = np.float32([[0, 0], [649, 0], [649, 899], [0, 899]])
    corners = np.float32([[150, 120], [640, 190], [600, 960], [110, 900]])
    matrix = cv2.getPerspectiveTransform(source, corners)
    inside = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), matrix, (w, h)) > 127
    image[inside] = cv2.warpPerspective(page, matrix, (w, h))[inside]
    result, _ = geometry.detect_page(image)
    assert result["found"], result["reason"]
    assert result["top_candidates"][0]["method"].startswith("texture_")
    assert np.mean(np.linalg.norm(np.float32(result["corners"]) - corners, axis=1)) < 12


def test_laws_energy_separates_blank_paper_from_grain():
    yy, xx = np.mgrid[0:200, 0:400].astype(np.float32)
    gray = np.where(xx < 200, 240, 215 + 14 * np.sin((xx + yy) / 2.3)).astype(np.uint8)
    energy = geometry.laws_texture_energy(gray, 9)
    assert energy[:, 20:180].max() < energy[:, 220:380].min()
