import argparse
import re
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.offsetbox import AnnotationBbox, OffsetImage  # noqa: E402
from matplotlib.patches import FancyBboxPatch, Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "docs" / "assets"
CHECKPOINTS = [("Raw photo", "raw"), ("Orientation", "v1_orient"), ("Page and perspective", "v1_rectify+orient"),
               ("Decimal-point cue", "v1_rectify+orient_punct"), ("Bar-chart cue", "v1_rectify+orient_bars"),
               ("New orientation", "rectify+orient")]
WRONG_LABEL = r"vtabfact-(?:\d-)?464$"
WRONG_PHOTO = r"test_augmented-[123]-1666$"
INK, MUTED, FAINT = "#111827", "#6b7280", "#9ca3af"
RAW, GAIN, TOGO, OWN, GOAL = "#d4d8de", "#1d4ed8", "#dbe7fb", "#f4f4f2", "#15803d"


def corrected(df: pd.DataFrame) -> pd.Series:
    right = df.score_format_robust >= 0.5
    fix = df.index.str.contains(WRONG_LABEL, regex=True)
    right[fix] = df.prediction[fix].astype(str).str.strip().str.lower().isin(["false", "0", "no"]).values
    return right


def load(subset: str, run: str, key: str) -> pd.DataFrame:
    path = ROOT / "results" / subset / run / "scored.csv"
    return pd.read_csv(path, dtype={"answer": str, "prediction": str}, keep_default_na=False).set_index(key)


def one(v: float) -> str:
    return str(Decimal(repr(float(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def draw(subset: str, checkpoints: list[tuple[str, float]], goal: float, photos: int, out: Path) -> None:
    start, now = checkpoints[0][1], checkpoints[-1][1]
    plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "svg.fonttype": "path", "hatch.linewidth": 0.8})
    fig = plt.figure(figsize=(10.5, 3.6), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-6, 106)
    ax.set_ylim(0, 36)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((-5, 0.8), 110, 34.4, boxstyle="round,pad=0,rounding_size=1.8", fc="white", ec="#e5e7eb", lw=1))
    title = ax.text(0, 31.4, f"{subset.capitalize()} photos ({photos})", fontsize=11, color=INK, weight="bold", va="baseline")
    fig.canvas.draw()
    x1 = ax.transData.inverted().transform(title.get_window_extent())[1, 0]
    share = (now - start) / (goal - start) * 100
    ax.text(x1 + 1.2, 31.4, f"raw {one(start)}  →  {one(now)}  of  {one(goal)}  ·  {share:.0f}% of the way",
            fontsize=10, color=MUTED, va="baseline")
    logo = ASSETS / "qwen_logo.png"
    if logo.exists():
        ax.add_artist(AnnotationBbox(OffsetImage(Image.open(logo).convert("RGBA"), zoom=0.07), (89.0, 31.95), frameon=False))
    ax.text(91.0, 31.4, "Qwen2.5-VL-7B", fontsize=10.5, color=INK, weight="bold", va="baseline")
    y, h = 11.5, 4.2
    ax.add_patch(Rectangle((0, y), 100, h, fc=OWN, ec="none"))
    ax.add_patch(Rectangle((0, y), start, h, fc=RAW, ec="none"))
    ax.add_patch(Rectangle((start, y), now - start, h, fc=GAIN, ec="none"))
    ax.add_patch(Rectangle((now, y), goal - now, h, fc=TOGO, ec="#93b4ef", hatch="////", lw=0))
    ax.add_patch(Rectangle((0, y), 100, h, fc="none", ec="#d1d5db", lw=0.8))
    ax.text(start / 2, y + h / 2, "already answered from the raw photo", fontsize=9.5, color="#374151", ha="center", va="center")
    ax.text((start + now) / 2, y + h / 2, f"+{one(now - start)}", fontsize=9.5, color="white", ha="center", va="center",
            weight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.25", fc=GAIN, ec="none"))
    ax.text((goal + 100) / 2, y + h / 2, "model's own\nerrors", fontsize=8.5, color=FAINT, ha="center", va="center", linespacing=1.1)
    top = y + h + 4.6
    ax.plot([goal, goal], [y - 0.8, top], color=GOAL, lw=2.2, solid_capstyle="butt")
    ax.add_patch(Rectangle((goal, top - 2.0), 3.2, 2.0, fc=GOAL, ec="none"))
    ax.text(goal + 4.2, top - 1.0, f"Goal {one(goal)}", fontsize=12.5, color=GOAL, weight="bold", va="center")
    ax.text(goal + 4.2, top - 3.3, "digital original", fontsize=9.5, color=GOAL, va="center")
    lx = [9 + i * (69 / max(len(checkpoints) - 1, 1)) for i in range(len(checkpoints))]
    for (name, v), x in zip(checkpoints, lx):
        final = name == checkpoints[-1][0]
        col = GAIN if final else INK
        ax.plot([v, v], [y, y + h], color="white", lw=1.6)
        ax.plot(v, y + h + 0.95, marker="v", ms=7, color=col, mec="white", mew=0.8, zorder=5)
        ax.plot([x + 3.5, v], [21.4, y + h + 2.1], color="#c7cbd1", lw=0.9)
        ax.text(x, 25.0, one(v), fontsize=15 if final else 13, color=col, weight="bold")
        ax.text(x, 22.3, name, fontsize=9.5, color=col, weight="bold" if final else "normal")
    for x in range(0, 101, 10):
        ax.plot([x, x], [y - 0.1, y - 0.9], color=FAINT, lw=0.8)
        ax.text(x, y - 2.4, str(x), fontsize=8.5, color=MUTED, ha="center")
    ax.text(100, y - 4.4, "accuracy %", fontsize=8.5, color=MUTED, ha="right")
    ax.text(0, 2.6, "Format-robust scoring (a trailing % and thousands separators ignored) with benchmark errors corrected: "
            "one wrong gold label fixed,", fontsize=8.3, color=MUTED)
    ax.text(0, 1.4, "three photos showing a different chart removed. Applied identically to every bar and to the digital goal.",
            fontsize=8.3, color=MUTED)
    fig.savefig(out, facecolor="white", metadata={"Date": None})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="dev")
    ap.add_argument("--output", type=Path, default=ASSETS / "progress.svg")
    args = ap.parse_args()
    base = load(args.subset, "raw", "index")
    photos = base.index[~base.index.str.contains(WRONG_PHOTO, regex=True)]
    points = [(name, float(corrected(load(args.subset, run, "index")).loc[photos].mean() * 100)) for name, run in CHECKPOINTS]
    clean = corrected(load(args.subset, "clean_raw", "group"))
    goal = float(base.loc[photos, "group"].map(clean).mean() * 100)
    draw(args.subset, points, goal, len(photos), args.output)
    print(", ".join(f"{n} {one(v)}" for n, v in points), f"| goal {one(goal)} | {len(photos)} photos -> {args.output}")


if __name__ == "__main__":
    main()
