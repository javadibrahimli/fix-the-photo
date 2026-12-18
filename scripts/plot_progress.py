import argparse
import sys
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
sys.path.insert(0, str(ROOT))
from bbl.corrections import corrected_right, load_corrections  # noqa: E402

ASSETS = ROOT / "docs" / "assets"
CHECKPOINTS = {
    "dev": [("Raw photo", "raw", False), ("Orientation", "v1_orient", False), ("Page + persp.", "v1_rectify+orient", False),
            ("Decimal points", "v1_rectify+orient_punct", False), ("Bar cue", "v1_rectify+orient_bars", False),
            ("New orient.", "v2_rectify+orient", False), ("Phase 2", "v4_rectify+orient", False),
            ("Char. shapes", "rectify+orient", False), ("AI backup", "rectify_ai+orient_ensemble", True)],
    "main": [("Raw photo", "raw", False), ("First version", "v1_rectify+orient_bars", False),
             ("New orientation", "v2_rectify+orient", False), ("Page detection", "v3_rectify+orient", False),
             ("Orientation fixes", "v4_rectify+orient", False), ("Character shapes", "rectify+orient", False),
             ("AI backup", "rectify_ai+orient_ensemble", True)],
    "full": [("Raw photo", "raw", False), ("Ours, frozen", "rectify+orient", False),
             ("AI backup", "rectify_ai+orient_ensemble", True)],
}
TITLES = {"dev": "Development", "main": "Held-out", "full": "Full benchmark"}
OUTPUTS = {"dev": "progress.svg", "main": "progress_heldout.svg", "full": "progress_full.svg"}
INK, MUTED, FAINT = "#111827", "#6b7280", "#9ca3af"
RAW, GAIN, TOGO, OWN, GOAL, NEURAL = "#d4d8de", "#1d4ed8", "#dbe7fb", "#f4f4f2", "#15803d", "#7c3aed"


def load(subset: str, run: str, key: str) -> pd.DataFrame:
    path = ROOT / "results" / subset / run / "scored.csv"
    return pd.read_csv(path, dtype={"answer": str, "prediction": str}, keep_default_na=False).set_index(key)


def one(v: float) -> str:
    return str(Decimal(repr(float(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def draw(title: str, checkpoints: list[tuple[str, float, bool]], goal: float | None, photos: int, corrections: str,
         out: Path) -> None:
    start = checkpoints[0][1]
    classical = [v for _, v, neural in checkpoints if not neural][-1]
    neural = [v for _, v, n in checkpoints if n]
    now = neural[-1] if neural else classical
    plt.rcParams.update({"font.family": ["Segoe UI", "Arial", "DejaVu Sans"], "svg.fonttype": "path", "hatch.linewidth": 0.8})
    fig = plt.figure(figsize=(10.5, 3.8), dpi=110)
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(-6, 106)
    ax.set_ylim(-1.2, 36)
    ax.axis("off")
    ax.add_patch(FancyBboxPatch((-5, -0.6), 110, 35.8, boxstyle="round,pad=0,rounding_size=1.8", fc="white", ec="#e5e7eb", lw=1))
    head = ax.text(0, 31.4, f"{title} photos ({photos})", fontsize=11, color=INK, weight="bold", va="baseline")
    fig.canvas.draw()
    x1 = ax.transData.inverted().transform(head.get_window_extent())[1, 0]
    text = f"raw {one(start)}  →  {one(classical)} classical"
    if goal is not None:
        text += f" ({(classical - start) / (goal - start) * 100:.0f}% of the way)"
    if neural:
        text += f"  ·  {one(now)} with AI backup"
        if goal is not None:
            text += f" ({(now - start) / (goal - start) * 100:.0f}%)"
    ax.text(x1 + 1.2, 31.4, text, fontsize=9.5, color=MUTED, va="baseline")
    logo = ASSETS / "qwen_logo.png"
    if logo.exists():
        ax.add_artist(AnnotationBbox(OffsetImage(Image.open(logo).convert("RGBA"), zoom=0.07), (89.0, 31.95), frameon=False))
    ax.text(91.0, 31.4, "Qwen2.5-VL-7B", fontsize=10.5, color=INK, weight="bold", va="baseline")
    y, h = 11.5, 4.2
    ax.add_patch(Rectangle((0, y), 100, h, fc=OWN, ec="none"))
    ax.add_patch(Rectangle((0, y), start, h, fc=RAW, ec="none"))
    ax.add_patch(Rectangle((start, y), classical - start, h, fc=GAIN, ec="none"))
    if now > classical:
        ax.add_patch(Rectangle((classical, y), now - classical, h, fc=NEURAL, ec="none"))
    if goal is not None:
        ax.add_patch(Rectangle((now, y), goal - now, h, fc=TOGO, ec="#93b4ef", hatch="////", lw=0))
    ax.add_patch(Rectangle((0, y), 100, h, fc="none", ec="#d1d5db", lw=0.8))
    ax.text(start / 2, y + h / 2, "already answered from the raw photo", fontsize=9.5, color="#374151", ha="center", va="center")
    ax.text((start + classical) / 2, y + h / 2, f"+{one(classical - start)}", fontsize=9.5, color="white", ha="center", va="center",
            weight="bold", zorder=6, bbox=dict(boxstyle="round,pad=0.25", fc=GAIN, ec="none"))
    if goal is not None:
        ax.text((goal + 100) / 2, y + h / 2, "model's own\nerrors", fontsize=8.5, color=FAINT, ha="center", va="center",
                linespacing=1.1)
        top = y + h + 4.6
        ax.plot([goal, goal], [y - 0.8, top], color=GOAL, lw=2.2, solid_capstyle="butt")
        ax.add_patch(Rectangle((goal, top - 2.0), 3.2, 2.0, fc=GOAL, ec="none"))
        ax.text(goal + 4.2, top - 1.0, f"Goal {one(goal)}", fontsize=12.5, color=GOAL, weight="bold", va="center")
        ax.text(goal + 4.2, top - 3.3, "digital original", fontsize=9.5, color=GOAL, va="center")
    lx = [3 + i * (78 / max(len(checkpoints) - 1, 1)) for i in range(len(checkpoints))]
    for (name, v, is_neural), x in zip(checkpoints, lx):
        last_classical = not is_neural and v == classical and name == [n for n, _, nn in checkpoints if not nn][-1]
        col = NEURAL if is_neural else (GAIN if last_classical else INK)
        strong = is_neural or last_classical
        ax.plot([v, v], [y, y + h], color="white", lw=1.6)
        ax.plot(v, y + h + 0.95, marker="v", ms=7, color=col, mec="white", mew=0.8, zorder=5)
        ax.plot([x + 3.5, v], [21.4, y + h + 2.1], color="#c7cbd1", lw=0.9)
        ax.text(x, 25.0, one(v), fontsize=15 if strong else 13, color=col, weight="bold")
        ax.text(x, 22.3, name, fontsize=9, color=col, weight="bold" if strong else "normal")
    for x in range(0, 101, 10):
        ax.plot([x, x], [y - 0.1, y - 0.9], color=FAINT, lw=0.8)
        ax.text(x, y - 2.4, str(x), fontsize=8.5, color=MUTED, ha="center")
    ax.text(100, y - 4.4, "accuracy %", fontsize=8.5, color=MUTED, ha="right")
    notes = ["Format-robust scoring (a trailing % and thousands separators ignored), identical for every bar"
             + (" and for the digital goal." if goal is not None else ".")]
    if corrections:
        notes.append(corrections)
    if neural:
        notes.append("Purple: an optional AI backup, used only where the classical steps give up "
                     "(no page found, or the orientation is not confident). Every other step is classical.")
    for k, line in enumerate(notes):
        ax.text(0, 3.0 - 1.2 * k, line, fontsize=8.3, color=MUTED)
    fig.savefig(out, facecolor="white", metadata={"Date": None} if out.suffix == ".svg" else None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--subset", default="dev", choices=sorted(CHECKPOINTS))
    ap.add_argument("--output", type=Path, default=None)
    args = ap.parse_args()
    out = args.output or ASSETS / OUTPUTS[args.subset]
    base = load(args.subset, "raw", "index")
    _, removed = corrected_right(base)
    photos = base.index[~removed.values]
    points = [(name, float(corrected_right(load(args.subset, run, "index"))[0].loc[photos].mean() * 100), neural)
              for name, run, neural in CHECKPOINTS[args.subset]]
    goal = None
    if (ROOT / "results" / args.subset / "clean_raw").exists():
        clean_right, _ = corrected_right(load(args.subset, "clean_raw", "group"))
        goal = float(base.loc[photos, "group"].map(clean_right).mean() * 100)
    labels = {g for g in base.loc[photos, "group"]} & set(_label_targets())
    note = ""
    if labels or removed.any():
        note = (f"Benchmark errors corrected (data/benchmark_corrections.csv): {len(labels)} wrong gold labels fixed, "
                f"{int(removed.sum())} photos of a different document removed.")
        if args.subset == "full":
            note += " Only the development and phase 2 photos were audited."
    draw(TITLES[args.subset], points, goal, len(photos), note, out)
    print(", ".join(f"{n} {one(v)}" for n, v, _ in points), f"| goal {one(goal) if goal is not None else '-'} | "
          f"{len(photos)} photos -> {out}")


def _label_targets() -> list[str]:
    c = load_corrections()
    return list(c.target[c.kind == "wrong_label"])


if __name__ == "__main__":
    main()
