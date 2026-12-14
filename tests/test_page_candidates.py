import cv2
import numpy as np

from bbl.preprocess import geometry
from bbl.preprocess.page_candidates import boundary_surface_conflict, clipped_candidates, isolated_frame_corners


def overlap(a, b):
    area, _ = cv2.intersectConvexConvex(a, b)
    return area / (cv2.contourArea(a) + cv2.contourArea(b) - area)


def test_clipped_page_uses_two_frame_sides():
    frame = np.zeros((500, 700), np.uint8)
    expected = np.float32([[0, 55], [699, 95], [699, 451], [0, 420]])
    cv2.fillConvexPoly(frame, expected.astype(np.int32), 255)
    edges = cv2.Canny(frame, 20, 50)
    distance = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
    candidates = clipped_candidates([frame], distance)

    assert candidates
    _, quad, _ = max(candidates, key=lambda candidate: candidate[0])
    assert overlap(quad, expected) > 0.95
    assert np.count_nonzero(quad[:, 0] == 0) == 2
    assert np.count_nonzero(quad[:, 0] == 699) == 2


def test_page_cut_by_the_frame_is_found_when_the_corner_search_gives_up(monkeypatch):
    image = np.full((500, 700, 3), 60, np.uint8)
    expected = np.float32([[0, 55], [699, 95], [699, 451], [0, 420]])
    cv2.fillConvexPoly(image, expected.astype(np.int32), (235, 235, 235))
    for y in range(150, 400, 45):
        cv2.putText(image, "Revenue 2019 2020", (120, y), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (40, 40, 40), 2)
    monkeypatch.setattr(geometry, "PAGE_ACCEPT_SCORE", 2.0)  # the corner search gives up
    monkeypatch.setattr(geometry, "screen_window", lambda *_: None)
    monkeypatch.setattr(geometry, "texture_sources", lambda gray, d, otsu: ([], np.zeros(gray.shape, bool)))
    page, _ = geometry.detect_page(image)
    assert page["reason"] == "frame_overflow" and page["method"] == "clipped_hough_frame"
    assert overlap(np.float32(page["corners"]), expected) > 0.95


def test_page_beyond_the_photo_is_filled_with_white(monkeypatch):
    image = np.full((400, 300, 3), 120, np.uint8)
    corners = [[20, 30], [280, 30], [280, 470], [20, 470]]
    page = dict(found=True, reason="frame_overflow", score=0.9, method="clipped_hough_frame", corners=corners)
    monkeypatch.setattr(geometry, "detect_page", lambda _: (page, None))
    out = geometry.rectify_rgb(image)
    assert (out[-40:] == 255).all() and (out[:300] == 120).all()


def test_veto_combines_line_and_surface_evidence():
    q = np.float32([[80, 80], [520, 80], [520, 420], [80, 420]])
    edges = np.zeros((500, 600), np.uint8)
    cv2.polylines(edges, [np.int32(q)], True, 255, 1)
    distance = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
    paper = np.zeros_like(edges)
    cv2.fillConvexPoly(paper, np.int32(q), 1)
    assert not boundary_surface_conflict(q, distance, paper)

    edges[:100] = 0
    distance = cv2.distanceTransform(np.uint8(edges == 0), cv2.DIST_L2, 3)
    assert not boundary_surface_conflict(q, distance, paper)

    paper[:, :340] = 0
    assert boundary_surface_conflict(q, distance, paper)


def test_veto_targets_isolated_frame_corners():
    false_frame = np.float32([[70, 0], [540, 144], [455, 499], [60, 408]])
    clipped_at_both_sides = np.float32([[0, 75], [599, 84], [599, 451], [0, 422]])

    assert isolated_frame_corners(false_frame, (500, 600))
    assert not isolated_frame_corners(clipped_at_both_sides, (500, 600))
