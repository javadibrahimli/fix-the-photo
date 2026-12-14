import cv2
import numpy as np

from bbl.preprocess import geometry, screen
from bbl.preprocess.synthetic import create_demo_page


def monitor(width=750, height=1000):
    rng = np.random.default_rng(0)
    return np.clip(rng.normal(32, 4, (height, width, 3)), 0, 255).astype(np.uint8)


def show(image, page, corners):
    source = np.float32([[0, 0], [649, 0], [649, 899], [0, 899]])
    matrix = cv2.getPerspectiveTransform(source, np.float32(corners))
    warped = cv2.warpPerspective(page, matrix, image.shape[1::-1])
    inside = cv2.warpPerspective(np.full(page.shape[:2], 255, np.uint8), matrix, image.shape[1::-1])
    image[inside > 0] = warped[inside > 0]
    return image


def edges_of(image):
    blur = cv2.GaussianBlur(cv2.cvtColor(image, cv2.COLOR_BGR2GRAY), (5, 5), 1)
    return np.bitwise_or.reduce([cv2.Canny(blur, lo, hi) for lo, hi in [(25, 75), (50, 150), (90, 220)]])


def test_small_window_on_a_dark_screen_is_found():
    corners = np.float32([[300, 380], [520, 392], [515, 690], [296, 682]])
    image = show(monitor(), create_demo_page(), corners)
    page, _ = geometry.detect_page(image)
    assert page["found"] and page["reason"] == "screen_window"
    assert np.mean(np.linalg.norm(np.float32(page["corners"]) - corners, axis=1)) < 6


def test_window_below_a_bright_toolbar_keeps_the_toolbar_side_open():
    image = monitor()
    image[:70] = 245
    image = show(image, create_demo_page(), [[150, 60], [600, 60], [600, 900], [150, 900]])
    found = screen.screen_window(image, edges_of(image))
    assert found is not None
    q = found["q"]
    assert np.all(np.abs(q[:, 0] - [150, 600, 600, 150]) < 6)
    assert np.all(q[:2, 1] < 2) and np.all(np.abs(q[2:, 1] - 900) < 6)


def test_nothing_is_found_without_a_dark_surround_or_a_rectangle():
    grey = np.full((1000, 750, 3), 150, np.uint8)
    grey = show(grey, create_demo_page(), [[200, 300], [500, 300], [500, 700], [200, 700]])
    assert screen.screen_window(grey, edges_of(grey)) is None
    blob = monitor()
    cv2.circle(blob, (375, 500), 200, (245, 245, 245), -1)
    assert screen.screen_window(blob, edges_of(blob)) is None
