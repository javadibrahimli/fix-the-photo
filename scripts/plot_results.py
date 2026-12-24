import sys
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import matplotlib
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.transforms import blended_transform_factory  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.scoring import summarize  # noqa: E402

ASSETS = ROOT / "docs" / "assets"
TASKS = ["DocVQA", "ChartQA", "TableVQA"]
INK, MUTED, GRID = "#1a1a1a", "#666666", "#e6e6e6"
OURS, RAW, PAPER, OTHER = "#1f4e9c", "#9a9a9a", "#4d4d4d", "#c8c8c8"

# WildDoc paper, Table 2: photo accuracy, and the 7B on the digital images
PAPER_ROWS = [
    ("Qwen2.5-VL-7B", {"DocVQA": 79.8, "ChartQA": 64.8, "TableVQA": 57.2}),
    ("Qwen2.5-VL-72B", {"DocVQA": 80.3, "ChartQA": 66.5, "TableVQA": 64.8}),
    ("InternVL2.5-78B-MPO", {"DocVQA": 69.5, "ChartQA": 43.8, "TableVQA": 45.8}),
    ("GPT-4o", {"DocVQA": 63.2, "ChartQA": 30.3, "TableVQA": 54.4}),
    ("Gemini-1.5-Pro", {"DocVQA": 81.0, "ChartQA": 30.6, "TableVQA": 67.3}),
    ("Doubao-1.5-Pro", {"DocVQA": 77.3, "ChartQA": 79.5, "TableVQA": 64.6}),
]
PAPER_DIGITAL_7B = {"DocVQA": 93.9, "ChartQA": 87.6, "TableVQA": 75.9}
# DocIntent (arXiv 2608.29037), Table 4: Qwen3.5-9B without and with DocIntent
DOCINTENT_9B = {"DocVQA": (82.5, 85.4), "ChartQA": (51.9, 53.6), "TableVQA": (71.1, 75.7)}
MODELS = [("Qwen2.5-VL-7B", "7b", ""), ("Qwen3.5-9B", "9b", "_qwen3.5-9b"), ("InternVL3.5-8B", "ivl", "_internvl3.5-8b")]
TURNS = [(0, "upright"), (90, "90° cw"), (180, "180°"), (270, "270° cw")]


def one(v: float) -> str:
    return str(Decimal(repr(float(v))).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def summary(subset: str, run: str) -> dict:
    s = pd.read_csv(ROOT / "results" / subset / run / "summary.csv")
    return dict(zip(s["bench"], s["accuracy"]))


def on_subset(subset: str, run: str, rows: str) -> dict:
    idx = pd.read_csv(ROOT / "data" / "subsets" / f"{rows}.csv")["index"]
    s = pd.read_csv(ROOT / "results" / subset / run / "scored.csv", dtype={"answer": str, "prediction": str},
                    keep_default_na=False).set_index("index").loc[idx].reset_index()
    s = summarize(s)
    return dict(zip(s["bench"], s["accuracy"]))


def numbers() -> dict:
    n = {}
    for _, model, tag in MODELS:
        for run in ("raw", "rectify+orient"):
            n[(model, run)] = {"DocVQA": summary("docvqa", run + tag)["DocVQA"]}
            if model == "7b":
                n[(model, run)].update(on_subset("full", run, "phase4_dev"))
                n[("7b_full", run)] = summary("full", run)
            else:
                n[(model, run)].update(summary("phase4_dev", run + tag))
    return n


def setup():
    plt.rcParams.update({"font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"],
                         "mathtext.fontset": "stix", "svg.fonttype": "path", "font.size": 10,
                         "axes.edgecolor": MUTED, "axes.linewidth": 0.6})


def clean(ax):
    for s in ("top", "right", "left"):
        ax.spines[s].set_visible(False)
    ax.tick_params(axis="y", length=0)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8.5, length=2.5, width=0.6)
    ax.grid(axis="x", color=GRID, lw=0.6, zorder=0)


def figure_literature(n: dict, out: Path):
    rows = [("Qwen2.5-VL-7B + our preprocessing", {t: n[("7b_full", "rectify+orient")].get(t, n[("7b", "rectify+orient")][t])
                                                     for t in TASKS}, "ours"),
            ("Qwen2.5-VL-7B, raw photo (our run)", {t: n[("7b_full", "raw")].get(t, n[("7b", "raw")][t])
                                                     for t in TASKS}, "raw")]
    rows += [(name, vals, "paper") for name, vals in PAPER_ROWS]
    ys = [len(rows) - i + (0.6 if i < 2 else 0) for i in range(len(rows))]
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.9), dpi=100, sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.235, right=0.985, top=0.92, bottom=0.08, wspace=0.08)
    titles = {"DocVQA": "DocVQA (ANLS)", "ChartQA": "ChartQA (relaxed accuracy)", "TableVQA": "TableVQA (accuracy)"}
    for ax, task in zip(axes, TASKS):
        clean(ax)
        ax.set_xlim(25, 100)
        ax.set_ylim(0.4, len(rows) + 1.7)
        ax.axvline(PAPER_DIGITAL_7B[task], color=MUTED, lw=0.8, ls=(0, (4, 3)), zorder=1)
        ax.text(PAPER_DIGITAL_7B[task] - 0.8, len(rows) + 1.35, "7B, digital image", ha="right", va="center",
                fontsize=7.5, color=MUTED, style="italic")
        ax.axhline(len(rows) - 1.2, color=GRID, lw=0.8, xmin=0, xmax=1)
        for y, (_, vals, kind) in zip(ys, rows):
            v = vals[task]
            style = {"ours": dict(s=46, c=OURS, ec=OURS), "raw": dict(s=34, c="white", ec=RAW),
                     "paper": dict(s=30, c=PAPER, ec=PAPER)}[kind]
            ax.plot([25, v], [y, y], color=GRID, lw=0.6, zorder=1)
            ax.scatter([v], [y], linewidths=1.1, zorder=3, **style)
            left = PAPER_DIGITAL_7B[task] - v < 8
            ax.text(v - 1.8 if left else v + 1.6, y, one(v), va="center", ha="right" if left else "left",
                    fontsize=8.2, color=OURS if kind == "ours" else INK, weight="bold" if kind == "ours" else "normal")
        ax.set_title(titles[task], fontsize=10.5, color=INK, pad=6)
    axes[0].set_yticks(ys, [r[0] for r in rows], fontsize=9)
    for lab, (_, _, kind) in zip(axes[0].get_yticklabels(), rows):
        if kind == "ours":
            lab.set_color(OURS)
            lab.set_fontweight("bold")
    tr = blended_transform_factory(axes[0].transAxes, axes[0].transData)
    axes[0].text(-0.035, len(rows) + 1.35, "This work", transform=tr, ha="right", va="center", fontsize=8.5,
                 color=OURS, style="italic")
    axes[0].text(-0.035, len(rows) - 1.5, "Reported in the WildDoc paper", transform=tr, ha="right",
                 va="center", fontsize=8.5, color=MUTED, style="italic")
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def figure_generalisation(n: dict, out: Path):
    fig = plt.figure(figsize=(10.2, 5.0), dpi=100)
    fig.patch.set_facecolor("white")
    a = fig.add_axes([0.105, 0.1, 0.5, 0.78])
    clean(a)
    y, ticks, labels = 12.9, [], []
    for gname, key, _ in MODELS:
        a.text(36, y + 0.75, gname, fontsize=9.5, weight="bold", color=INK, va="center")
        for task in TASKS:
            r, c = n[(key, "raw")][task], n[(key, "rectify+orient")][task]
            a.plot([r, c], [y, y], color="#b9c9e6", lw=3.2, solid_capstyle="round", zorder=2)
            a.scatter([r], [y], s=34, c="white", edgecolors=RAW, linewidths=1.1, zorder=3)
            a.scatter([c], [y], s=42, c=OURS, zorder=4)
            a.text(r - 0.8, y, one(r), ha="right", va="center", fontsize=8, color=MUTED)
            a.text(c + 0.8, y, one(c), ha="left", va="center", fontsize=8.2, color=INK)
            a.text(c + 4.2, y, "+" + one(c - r), ha="left", va="center", fontsize=8.6, color=OURS, weight="bold")
            ticks.append(y)
            labels.append(task)
            y -= 1
        y -= 1.3
    a.set_yticks(ticks, labels, fontsize=9)
    a.set_xlim(35, 95)
    a.set_ylim(-0.2, 14.2)
    a.set_xlabel("Accuracy (%)", fontsize=9, color=MUTED)
    a.legend(handles=[Line2D([], [], marker="o", ls="", mfc="white", mec=RAW, ms=6, label="raw photo"),
                      Line2D([], [], marker="o", ls="", color=OURS, ms=6, label="after our preprocessing")],
             loc="lower right", frameon=False, fontsize=8.2)
    a.set_title("(a) Raw photo and corrected photo, the same photos for all three models", loc="left", fontsize=10.5,
                color=INK, pad=8)

    b = fig.add_axes([0.73, 0.1, 0.25, 0.78])
    clean(b)
    for i, task in enumerate(TASKS):
        ours = n[("9b", "rectify+orient")][task] - n[("9b", "raw")][task]
        base, di = DOCINTENT_9B[task]
        yy = 2 - i
        b.barh(yy + 0.18, ours, height=0.34, color=OURS, zorder=3)
        b.barh(yy - 0.18, di - base, height=0.34, color=OTHER, zorder=3)
        b.text(ours + 0.15, yy + 0.18, "+" + one(ours), va="center", fontsize=8.2, color=OURS, weight="bold")
        b.text(di - base + 0.15, yy - 0.18, "+" + one(di - base), va="center", fontsize=8.2, color=INK)
    b.set_yticks([2, 1, 0], TASKS, fontsize=9)
    b.set_xlim(0, 10)
    b.set_ylim(-0.6, 2.75)
    b.set_xlabel("Gain over the raw photo (points)", fontsize=9, color=MUTED)
    b.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=OURS), plt.Rectangle((0, 0), 1, 1, color=OTHER)],
             labels=["ours", "DocIntent"], loc="lower right", frameon=False, fontsize=8.2)
    b.set_title("(b) Same-model gain, Qwen3.5-9B", loc="left", fontsize=10.5, color=INK, pad=8)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def by_turn() -> dict:
    match = pd.read_csv(ROOT / "results" / "full" / "clean_match.csv")
    match = match[match["valid"]].set_index("index")["rotation_cw"]
    idx = pd.read_csv(ROOT / "data" / "subsets" / "phase4_dev.csv")["index"]
    res = {}
    for _, key, tag in MODELS:
        for run in ("raw", "rectify+orient"):
            subset = "full" if key == "7b" else "phase4_dev"
            s = pd.read_csv(ROOT / "results" / subset / (run + tag) / "scored.csv", dtype={"answer": str},
                            keep_default_na=False).set_index("index")
            s = s.loc[s.index.intersection(idx).intersection(match.index)]
            turn = match.loc[s.index]
            res[(key, run)] = {t: (s["score"][turn == t].mean() * 100, int((turn == t).sum())) for t, _ in TURNS}
    return res


def figure_rotation(res: dict, out: Path):
    fig, axes = plt.subplots(1, 3, figsize=(10.2, 3.3), dpi=100, sharey=True)
    fig.patch.set_facecolor("white")
    fig.subplots_adjust(left=0.07, right=0.99, top=0.86, bottom=0.2, wspace=0.08)
    xs = list(range(len(TURNS)))
    for ax, (name, key, _) in zip(axes, MODELS):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        ax.grid(axis="y", color=GRID, lw=0.6, zorder=0)
        ax.tick_params(colors=MUTED, labelsize=8.5, length=2.5, width=0.6)
        raw = [res[(key, "raw")][t][0] for t, _ in TURNS]
        fix = [res[(key, "rectify+orient")][t][0] for t, _ in TURNS]
        ax.plot(xs, raw, color=RAW, lw=1.1, zorder=2)
        ax.plot(xs, fix, color=OURS, lw=1.6, zorder=3)
        ax.scatter(xs, raw, s=34, c="white", edgecolors=RAW, linewidths=1.1, zorder=4)
        ax.scatter(xs, fix, s=42, c=OURS, zorder=5)
        for x, r, c in zip(xs, raw, fix):
            ax.text(x, r - 4.2, one(r), ha="center", va="top", fontsize=8, color=MUTED)
            ax.text(x, c + 3.2, one(c), ha="center", va="bottom", fontsize=8.2, color=OURS, weight="bold")
        n = [res[(key, "raw")][t][1] for t, _ in TURNS]
        ax.set_xticks(xs, [f"{lab}\n{k:,} photos" for (_, lab), k in zip(TURNS, n)], fontsize=8.5)
        ax.set_xlim(-0.45, len(TURNS) - 0.55)
        ax.set_ylim(0, 100)
        ax.set_title(name, fontsize=10.5, color=INK, pad=6)
    axes[0].set_ylabel("Accuracy (%)", fontsize=9, color=MUTED)
    axes[0].legend(handles=[Line2D([], [], marker="o", color=RAW, mfc="white", mec=RAW, ms=6, label="raw photo"),
                            Line2D([], [], marker="o", color=OURS, ms=6, label="after our preprocessing")],
                   loc="lower left", frameon=False, fontsize=8.2)
    fig.savefig(out, facecolor="white")
    plt.close(fig)


def main():
    setup()
    n = numbers()
    figure_literature(n, ASSETS / "results_wilddoc.svg")
    figure_generalisation(n, ASSETS / "results_generalisation.svg")
    rot = by_turn()
    figure_rotation(rot, ASSETS / "results_rotation.svg")
    for key, vals in rot.items():
        print(key, {t: (one(v), k) for t, (v, k) in vals.items()})
    for key, vals in n.items():
        print(key, {t: one(v) for t, v in vals.items() if t in TASKS or t == "WildDoc"})


if __name__ == "__main__":
    main()
