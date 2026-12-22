import numpy as np

from . import register


def page_found_earlier(info: dict) -> bool:
    return any(isinstance(s, dict) and s.get("page", {}).get("found") for s in info.get("_earlier", {}).values())


def paper_page_earlier(info: dict) -> bool:
    # a page was found and it is paper, not a screen: text must then sit on a bright background
    pages = [s["page"] for s in info.get("_earlier", {}).values() if isinstance(s, dict) and s.get("page", {}).get("found")]
    return bool(pages) and pages[0].get("method") != "screen_window"


@register("crop")
def crop(image: np.ndarray, info: dict) -> np.ndarray:
    from .geometry import crop_rgb

    return crop_rgb(image, info)


@register("rectify")
def rectify(image: np.ndarray, info: dict) -> np.ndarray:
    from .geometry import rectify_rgb

    return rectify_rgb(image, info, aspect="quad")


@register("rectify_ai")
def rectify_ai(image: np.ndarray, info: dict) -> np.ndarray:
    from .geometry import rectify_rgb

    return rectify_rgb(image, info, aspect="quad", ai_fallback=True)


@register("rectify_a4")
def rectify_a4(image: np.ndarray, info: dict) -> np.ndarray:
    from .geometry import rectify_rgb

    return rectify_rgb(image, info, aspect="a4")


@register("orient")
def orient(image: np.ndarray, info: dict) -> np.ndarray:
    from .orientation.fusion import orient_rgb

    return orient_rgb(image, info, page_found=page_found_earlier(info), paper=paper_page_earlier(info))


@register("orient_ai")
def orient_ai(image: np.ndarray, info: dict) -> np.ndarray:
    from .orientation.fusion import orient_rgb

    return orient_rgb(image, info, page_found=page_found_earlier(info), ai_fallback=True, paper=paper_page_earlier(info))


@register("orient_ensemble")
def orient_ensemble(image: np.ndarray, info: dict) -> np.ndarray:
    from .orientation.fusion import orient_rgb

    return orient_rgb(image, info, page_found=page_found_earlier(info), ai_fallback=True, paper=paper_page_earlier(info),
                      ensemble=True)


@register("orient_rules")
def orient_rules(image: np.ndarray, info: dict) -> np.ndarray:
    from .orientation.ocr import reading_orient_rgb

    return reading_orient_rgb(image, info, orientation_mode="geometry")


@register("orient_auto")
def orient_auto(image: np.ndarray, info: dict) -> np.ndarray:
    from .orientation.ocr import reading_orient_rgb

    return reading_orient_rgb(image, info, orientation_mode="auto")


@register("scan")
def scan(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import preprocess_rgb

    return preprocess_rgb(image, info, orientation="geometry")


@register("scan_ocr")
def scan_ocr(image: np.ndarray, info: dict) -> np.ndarray:
    from .scan import preprocess_rgb

    return preprocess_rgb(image, info, orientation="auto")


@register("single_photo")
def single_photo(image: np.ndarray, info: dict) -> np.ndarray:
    from . import apply_pipeline
    from .single_photo import finish_photo, readable

    rect, steps = apply_pipeline(image, "rectify")
    page = steps["rectify"]["page"]
    step = {"_earlier": steps}
    oriented = orient(rect, step)
    decision = step["orientation"]
    turn, reason = readable(rect, decision, page["found"])
    if turn != decision["clockwise"]:
        decision["previous"] = decision["clockwise"]
        decision["clockwise"] = turn
        oriented = np.rot90(rect, -turn // 90).copy()
    info.update(page=page, orientation=decision, verification=reason)
    return finish_photo(image, oriented, page, decision, info)
