import numpy as np
import pytest

from bbl.preprocess import apply_pipeline
from bbl.preprocess.fallback import fallback_view
from bbl.preprocess.imaging import quarter_turn
from bbl.preprocess.orientation import charshape, fusion
from bbl.preprocess.synthetic import create_demo_page


@pytest.fixture(scope="module")
def page():
    return create_demo_page()


def test_model_weights_match_the_feature_layout():
    w = charshape.weights()
    assert w["coef"].shape == (4, 391) and w["mean"].shape == (391,)
    f = fusion.weights()
    assert f["axis_coef"].shape == (10,) and f["dir_coef"].shape == (6,)


def test_character_vote_prefers_the_true_rotation(page):
    votes, n = charshape.character_vote(page, 1300)
    assert n > 100
    assert int(np.argmax(votes)) == 0


@pytest.mark.parametrize("turn", [0, 90, 180, 270])
@pytest.mark.parametrize("page_found", [True, False])
def test_turned_page_is_put_upright(page, turn, page_found):
    r = fusion.estimate_rotation(quarter_turn(page, turn)[0], page_found)
    assert r["confident"]
    assert (r["clockwise"] + turn) % 360 == 0


def test_blank_image_is_left_alone():
    r = fusion.estimate_rotation(np.full((300, 200, 3), 255, np.uint8), False)
    assert r["clockwise"] == 0 and not r["confident"]


def test_fallback_view_keeps_a_colour_image(page):
    view, log = fallback_view(page)
    assert view.ndim == 3 and min(view.shape[:2]) > 100
    assert not log["inverted"]


def test_orient_knows_whether_rectify_found_a_page(page):
    rgb = np.ascontiguousarray(quarter_turn(page, 90)[0][..., ::-1])
    out, info = apply_pipeline(rgb, "orient")
    assert info["orient"]["orientation"]["view"] != "page"
    assert out.shape[:2] == page.shape[:2]
