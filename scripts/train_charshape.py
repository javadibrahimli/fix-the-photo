import argparse
import random
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess.imaging import quarter_turn  # noqa: E402
from bbl.preprocess.orientation.charshape import MODEL, character_components, hog_features  # noqa: E402

FONT_NAMES = ["arial.ttf", "arialbd.ttf", "times.ttf", "timesbd.ttf", "calibri.ttf", "calibrib.ttf", "verdana.ttf",
              "tahoma.ttf", "georgia.ttf", "segoeui.ttf", "segoeuib.ttf", "framd.ttf", "trebuc.ttf", "cambriab.ttf",
              "Candara.ttf", "corbel.ttf", "consola.ttf"]
WORDS = ("the of and to in is for on that by with as at from this are be or an was which year share total revenue "
         "million billion percent number of people sales market growth income expenses net cash assets liabilities "
         "average rate population country united states china india germany france japan brazil january february "
         "march april may june july august september october november december source survey respondents adults "
         "republican democrat other party public opinion change compared index value price cost quarter fiscal "
         "company group region north south east west europe asia africa americas total weighted estimate "
         "operating interest tax deferred equity shares common stock dividends per basic diluted earnings loss "
         "players team club season games goals points rank name date released free transfer fee age height weight "
         "highest lowest score election votes candidate county district state city league world cup film director").split()
PER_ROTATION = 160
FONTS: list[str] = []


def token(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.45:
        w = rng.choice(WORDS)
        return w.capitalize() if rng.random() < 0.3 else (w.upper() if rng.random() < 0.05 else w)
    if r < 0.6:
        return str(rng.randint(1990, 2024))
    if r < 0.75:
        return f"{rng.uniform(0, 100):.{rng.choice([0, 1, 2])}f}" + rng.choice(["", "", "%", "%"])
    if r < 0.88:
        return f"{rng.randint(1, 999):,}" + rng.choice(["", ",", ".5"]) if rng.random() < 0.5 else f"${rng.randint(1, 99999):,}"
    return rng.choice(["(", "-"]) + str(rng.randint(1, 999)) + rng.choice([")", ""])


def render_page(seed: int) -> np.ndarray:
    rng = random.Random(seed)
    w, h = rng.randint(700, 1100), rng.randint(500, 900)
    paper = rng.randint(200, 255)
    img = Image.new("RGB", (w, h), (paper, paper, paper))
    draw = ImageDraw.Draw(img)
    size = rng.randint(11, 30)
    font = ImageFont.truetype(rng.choice(FONTS), size)
    y = rng.randint(5, 40)
    while y < h - size * 1.5:
        x = rng.randint(5, 60)
        columns = rng.random() < 0.5
        while x < w - 40:
            t = token(rng) if not columns else (token(rng) + (" " + token(rng) if rng.random() < 0.4 else ""))
            ink = rng.randint(0, 90)
            colour = (ink, ink, ink) if rng.random() < 0.85 else tuple(rng.randint(0, 140) for _ in range(3))
            draw.text((x, y), t, font=font, fill=colour)
            x += draw.textlength(t + (" " * rng.randint(3, 10) if columns else " "), font=font)
        y += int(size * rng.uniform(1.25, 2.2))
    a = cv2.cvtColor(np.asarray(img), cv2.COLOR_RGB2BGR)
    blur = rng.uniform(0.0, 1.3)
    if blur > 0.2:
        a = cv2.GaussianBlur(a, (0, 0), blur)
    noise = np.random.default_rng(seed).normal(0, rng.uniform(0, 8), a.shape)
    a = np.clip(a.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    quality = rng.randint(35, 90)
    return cv2.imdecode(cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, quality])[1], cv2.IMREAD_COLOR)


def page_rows(seed: int) -> tuple[np.ndarray, np.ndarray]:
    page = render_page(seed)
    rng = np.random.default_rng(seed)
    xs, ys = [], []
    for k in range(4):
        labels, stats = character_components(quarter_turn(page, 90 * k)[0], max(page.shape[:2]))
        ids = np.arange(len(stats))
        if len(ids) > PER_ROTATION:
            ids = rng.choice(ids, PER_ROTATION, replace=False)
        unit = float(np.median(stats[:, 3])) if len(stats) else 1.0
        f = [hog_features((labels[y:y + h, x:x + w] == j + 1).astype(np.uint8) * 255, w, h, unit)
             for j in ids for x, y, w, h, _ in [stats[j]]]
        xs.append(np.asarray(f, np.float32).reshape(-1, 391))
        ys.append(np.full(len(f), k))
    return np.concatenate(xs), np.concatenate(ys)


def init(fonts: list[str]) -> None:
    FONTS[:] = fonts


def main():
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler

    ap = argparse.ArgumentParser()
    ap.add_argument("--font-dir", type=Path, default=Path("C:/Windows/Fonts"))
    ap.add_argument("--pages", type=int, default=600)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--output", type=Path, default=MODEL)
    args = ap.parse_args()
    fonts = [str(args.font_dir / f) for f in FONT_NAMES if (args.font_dir / f).exists()]
    if not fonts:
        ap.error(f"no training fonts found in {args.font_dir}")
    print(f"{len(fonts)} fonts, {args.pages} synthetic pages")
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(fonts,)) as ex:
        train = list(ex.map(page_rows, range(1000, 1000 + args.pages)))
        test = list(ex.map(page_rows, range(5000, 5060)))
    x, y = np.concatenate([a for a, _ in train]), np.concatenate([b for _, b in train])
    xt, yt = np.concatenate([a for a, _ in test]), np.concatenate([b for _, b in test])
    scaler = StandardScaler().fit(x)
    model = LogisticRegression(C=0.5, max_iter=400).fit(scaler.transform(x), y)
    accuracy = (model.predict(scaler.transform(xt)) == yt).mean() * 100
    print(f"characters {len(x)}; per-character accuracy on held-out pages {accuracy:.1f}% (chance 25%)")
    np.savez(args.output, mean=scaler.mean_, scale=scaler.scale_, coef=model.coef_, intercept=model.intercept_)
    print(f"-> {args.output}")


if __name__ == "__main__":
    main()
