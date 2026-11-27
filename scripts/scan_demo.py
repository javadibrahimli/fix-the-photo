"""Per-stage before/after panels of the scan pipeline, for visual inspection.

    python scripts/scan_demo.py --input data/images --limit 40 --output results/scan_demo
    python scripts/scan_demo.py --self-test

Writes, per photo, every intermediate stage, a before/after panel per stage, an
all-steps sheet, the final color and binary outputs and a JSON report, plus an
index.html for browsing. Outputs go to results/ (ignored by git): they are
derived from WildDoc photos and must not be committed.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import platform
import shutil
import sys
import textwrap
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from bbl.preprocess.scan import (  # noqa: E402
    _pipeline_bgr,
    axis_orientation,
    detect_page,
    diagnostics,
    estimate_skew,
    order_quad,
    parse_osd,
    perspective,
    quarter_turn,
    robust_skew,
    rotate_expand,
    sauvola,
    score_ocr_tsv,
    small,
    write,
)

DEFAULT_OUTPUT = ROOT / "results/scan_demo"
EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".bmp", ".webp"}


def save_json(path: Path, obj: Any) -> None:
    path.write_text(
        json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )


def read(path: Path) -> tuple[np.ndarray, int]:
    # EXIF is applied BEFORE corner detection. JSON coordinates refer to this raster.
    with Image.open(path) as src:
        if src.width * src.height > 45_000_000:
            raise ValueError("Input exceeds 45 megapixels")
        exif = int(src.getexif().get(274, 1))
        oriented = ImageOps.exif_transpose(src)
        if oriented.mode in ("RGBA", "LA") or "transparency" in oriented.info:
            rgba = oriented.convert("RGBA")
            bg = Image.new("RGBA", rgba.size, "white")
            oriented = Image.alpha_composite(bg, rgba)
        im = cv2.cvtColor(np.asarray(oriented.convert("RGB")), cv2.COLOR_RGB2BGR)
    if min(im.shape[:2]) < 32:
        raise ValueError("Input shorter side must be >=32 pixels")
    return im, exif



STAGE_TITLES = {
    "input_exif": "Input and EXIF orientation",
    "dewarp": "Curved boundary flattening",
    "background": "Remove surroundings outside paper",
    "corners": "Document corners and boundary verification",
    "perspective": "Perspective rectification from the four corners",
    "orientation": "Rotation into reading orientation",
    "deskew": "Residual text-line deskew",
    "denoise": "Edge-preserving denoising",
    "illumination": "Shadow and illumination correction",
    "tone": "Brightness or local contrast adjustment",
    "sharpen": "Conservative sharpening",
    "grayscale": "Text branch: grayscale conversion",
    "sauvola": "Text branch: Sauvola binarization",
}


def font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "DejaVuSans.ttf",
    ]:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def rgb_image(array: np.ndarray) -> Image.Image:
    return Image.fromarray(
        cv2.cvtColor(array, cv2.COLOR_BGR2RGB) if array.ndim == 3 else array
    ).convert("RGB")


def before_after(
    before: np.ndarray, after: np.ndarray, title: str, detail: str, status: str
) -> Image.Image:
    """Same-size panels preserve aspect ratio; original dimensions are displayed."""
    canvas = Image.new("RGB", (1440, 590), "#eef2f6")
    draw = ImageDraw.Draw(canvas)
    draw.text((24, 15), title, font=font(25), fill="#162b42")
    draw.text((24, 53), status, font=font(18), fill="#225b76")
    for i, (label, array) in enumerate([("BEFORE", before), ("AFTER", after)]):
        x = 24 + i * 716
        draw.rounded_rectangle((x, 85, x + 692, 510), radius=8, fill="white")
        draw.text(
            (x + 14, 94),
            f"{label}  |  {array.shape[1]} × {array.shape[0]} px",
            font=font(19),
            fill="#283d50",
        )
        panel = rgb_image(array)
        panel.thumbnail((660, 365), Image.Resampling.LANCZOS)
        canvas.paste(panel, (x + 346 - panel.width // 2, 133 + (365 - panel.height) // 2))
    for j, line in enumerate(textwrap.wrap(detail, width=133)[:2]):
        draw.text((24, 528 + j * 24), line, font=font(18), fill="#3c4c5e")
    return canvas


def overview(folder: Path, steps: list[dict[str, Any]], input_name: str) -> None:
    width, row_height = 1440, 590
    canvas = Image.new("RGB", (width, 110 + row_height * len(steps)), "#dce4ed")
    draw = ImageDraw.Draw(canvas)
    draw.text(
        (24, 16),
        "DOCUMENT PREPROCESSING — BEFORE / AFTER AT EVERY STEP",
        font=font(28),
        fill="#162b42",
    )
    draw.text((24, 63), input_name[:110], font=font(18), fill="#3c4c5e")
    for i, step in enumerate(steps):
        with Image.open(folder / step["comparison_file"]) as panel:
            panel = panel.resize((1440, row_height), Image.Resampling.LANCZOS)
            canvas.paste(panel, (0, 110 + i * row_height))
    canvas.save(folder / "all_steps.jpg", quality=92, subsampling=0)




def process(path: Path, folder: Path, args: SimpleNamespace) -> dict[str, Any]:
    start = time.perf_counter()
    folder.mkdir(parents=True, exist_ok=True)
    im, exif = read(path)
    initial = diagnostics(im)
    report = dict(
        input=path.name,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        exif_orientation=exif,
        input_metrics=initial,
        stages=[],
        warnings=[],
    )
    steps = report["stages"]
    with Image.open(path) as raw:
        previous = cv2.cvtColor(np.asarray(raw.convert("RGB")), cv2.COLOR_RGB2BGR)

    def stage(
        name,
        image,
        applied=True,
        reason="",
        visualization=False,
        description="",
        **params,
    ):
        nonlocal previous
        filename = f"{len(steps):02d}_{name}.png"
        comparison_file = f"before_after/{len(steps):02d}_{name}.jpg"
        write(folder / filename, image)
        title = f"{len(steps):02d}. {STAGE_TITLES[name]}"
        status = (
            "ANNOTATION ONLY"
            if visualization
            else "APPLIED"
            if applied
            else "SKIPPED / NO CHANGE NEEDED"
        )
        panel = before_after(previous, image, title, description or reason, status)
        (folder / "before_after").mkdir(exist_ok=True)
        panel.save(folder / comparison_file, quality=91, subsampling=0)
        steps.append(
            dict(
                name=name,
                title=STAGE_TITLES[name],
                file=filename,
                comparison_file=comparison_file,
                applied=bool(applied),
                visualization=visualization,
                reason=reason,
                description=description,
                parameters=params,
                input_size_wh=[previous.shape[1], previous.shape[0]],
                size_wh=[image.shape[1], image.shape[0]],
            )
        )
        if not visualization:
            previous = image.copy()

    stage(
        "input_exif",
        im,
        exif != 1,
        "EXIF orientation applied before analysis",
        description=f"EXIF orientation: {exif}. Subsequent corner coordinates refer to the oriented raster.",
    )
    im, binary = _pipeline_bgr(
        im, args, report, stage, lambda name, image: write(folder / name, image)
    )
    overview(folder, steps, path.name)
    report["seconds"] = time.perf_counter() - start
    report["status"] = (
        "processed"
        if report["page_detection"]["found"]
        and report["reading_orientation"]["semantic_direction_resolved"]
        else "review_required"
    )
    # Small 3-panel contact sheet; original / corrected color / binary.
    canvas = np.full((320, 3 * 300, 3), 240, np.uint8)
    original, _ = read(path)
    for i, (label, panel) in enumerate(
        [
            ("INPUT", original),
            ("COLOR", im),
            ("BINARY", cv2.cvtColor(binary, cv2.COLOR_GRAY2BGR)),
        ]
    ):
        panel = small(panel, 280)
        ph, pw = panel.shape[:2]
        canvas[30 : 30 + ph, i * 300 : i * 300 + pw] = panel
        cv2.putText(canvas, label, (i * 300 + 5, 22), 0, 0.6, (0, 0, 0), 1)
    write(folder / "comparison.png", canvas)
    save_json(folder / "report.json", report)
    return report


def self_test(output: Path = DEFAULT_OUTPUT) -> int:
    """Known geometry, threshold math, skew sign, safe rejection; no real-label leakage."""
    results = []

    def check(name, passed, **data):
        results.append(dict(test=name, passed=bool(passed), **data))

    q = np.float32([[70, 80], [520, 45], [550, 650], [50, 670]])
    for perm in [q, q[[2, 0, 3, 1]], q[::-1]]:
        check("corner_order", np.allclose(order_quad(perm), q))
    page = np.full((600, 450, 3), 235, np.uint8)
    for y in range(55, 550, 28):
        cv2.putText(page, "Document 123.45 test", (25, y), 0, 0.55, (25, 25, 25), 1)
    m = cv2.getPerspectiveTransform(np.float32([[0, 0], [449, 0], [449, 599], [0, 599]]), q)
    photo = cv2.warpPerspective(page, m, (620, 730), borderValue=(45, 60, 70))
    det, _ = detect_page(photo)
    err = (
        float(np.mean(np.linalg.norm(np.array(det["corners"]) - q, axis=1)))
        if det["found"]
        else 999.0
    )
    check("synthetic_corner_detection", det["found"] and err < 8, mean_corner_error_px=err)
    if det["found"]:
        rectified, matrix = perspective(photo, det["corners"], 1600)
        mapped = cv2.perspectiveTransform(np.float32(det["corners"]).reshape(1, 4, 2), matrix)[0]
        expected = np.float32(
            [
                [0, 0],
                [rectified.shape[1] - 1, 0],
                [rectified.shape[1] - 1, rectified.shape[0] - 1],
                [0, rectified.shape[0] - 1],
            ]
        )
        check("homography_mapping", np.max(np.abs(mapped - expected)) < 0.01)
    for val in [0, 127, 255]:
        b, _ = sauvola(np.full((64, 80), val, np.uint8), 25)
        check(f"sauvola_constant_{val}", np.all(b == (0 if val == 0 else 255)))
    rng = np.random.default_rng(7)
    g = rng.integers(0, 256, (37, 43), dtype=np.uint8)
    b, _ = sauvola(g, 9)
    # Independent direct local-window moments at interior pixels.
    passed = True
    for y, x in [(10, 10), (20, 30), (12, 17)]:
        block = g[y - 4 : y + 5, x - 4 : x + 5].astype(float)
        t = block.mean() * (1 + 0.2 * (block.std() / 128 - 1))
        passed &= b[y, x] == (255 if g[y, x] > t else 0)
    check("sauvola_direct_formula", passed)
    ruled = page.copy()
    for y in range(70, 560, 40):
        cv2.line(ruled, (25, y), (425, y), (40, 40, 40), 1)
    for angle in [-4.0, 4.0]:
        tilted, _ = rotate_expand(ruled, angle)
        correction, info = estimate_skew(cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY))
        check(f"deskew_sign_{angle}", abs(correction + angle) < 1, estimated=correction)
    blank, _ = detect_page(np.full((400, 300, 3), 255, np.uint8))
    check("blank_abstention", not blank["found"])
    sample = np.arange(7 * 11, dtype=np.uint8).reshape(7, 11)
    for turn in [0, 90, 180, 270]:
        rotated, transform = quarter_turn(sample, turn)
        ok = True
        for y, x in [(0, 0), (6, 10), (2, 8)]:
            xx, yy, _ = np.rint(transform @ np.array([x, y, 1])).astype(int)
            ok &= rotated[yy, xx] == sample[y, x]
        check(f"quarter_turn_matrix_{turn}", ok)
    check(
        "osd_output_parsing",
        parse_osd(
            "Orientation in degrees: 90\nRotate: 270\nOrientation confidence: 22.5\nScript: Latin\n"
        )
        == dict(clockwise=270, confidence=22.5, script="Latin"),
    )
    check("osd_invalid_output", parse_osd("Too few characters") is None)
    text_page = np.full((900, 650, 3), 255, np.uint8)
    for y in range(45, 860, 33):
        cv2.putText(
            text_page,
            "This is a sample document line of text.",
            (25, y),
            0,
            0.65,
            (0, 0, 0),
            1,
            cv2.LINE_AA,
        )
    for turn in [0, 90]:
        rotated, _ = quarter_turn(text_page, turn)
        evidence = axis_orientation(rotated)
        check(f"text_axis_{turn}", evidence["accepted"] == bool(turn), estimate=evidence)
    for angle in [-3.7, 3.7]:
        tilted, _ = rotate_expand(text_page, angle)
        correction, info = robust_skew(cv2.cvtColor(tilted, cv2.COLOR_BGR2GRAY))
        check(
            f"projection_skew_{angle}",
            abs(correction + angle) < 0.35,
            estimated=correction,
        )
    header = "level\tconf\ttext\n"
    meaningful = score_ocr_tsv(header + "5\t90\tdocument\n5\t95\t2026\n")
    junk = score_ocr_tsv(header + "5\t95\t|\n5\t99\t6\n5\t20\twrong\n")
    check(
        "readability_tokens",
        meaningful["tokens"] == 2
        and meaningful["alpha_chars"] == 8
        and meaningful["numeric_chars"] == 4,
    )
    check("readability_reject_symbols_single_digits", junk["score"] == 0)
    output.mkdir(parents=True, exist_ok=True)
    save_json(output / "self_test.json", results)
    print(json.dumps(results, indent=2))
    return 0 if all(r["passed"] for r in results) else 2


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--input", type=Path, help="folder of photos (searched recursively)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--limit", type=int, default=40)
    parser.add_argument("--max-side", type=int, default=2200)
    parser.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=None,
        help="Override automatic reading direction; clockwise after perspective, all inputs",
    )
    parser.add_argument(
        "--orientation", choices=["auto", "geometry", "osd", "off"], default="geometry"
    )
    parser.add_argument("--osd-min-confidence", type=float, default=15.0)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(0)
    if args.self_test:
        return self_test(args.output)
    if args.input is None:
        parser.error("--input is required")
    if args.limit < 1 or not 256 <= args.max_side <= 5000:
        parser.error("--limit >=1 and 256 <= --max-side <=5000 required")
    if (
        args.input.resolve() == args.output.resolve()
        or args.input.resolve() in args.output.resolve().parents
    ):
        parser.error("Output must be outside input")
    paths = sorted(
        p for p in args.input.rglob("*") if p.suffix.lower() in EXTENSIONS and p.is_file()
    )[: args.limit]
    if not paths:
        parser.error("No images found")
    args.output.mkdir(parents=True, exist_ok=True)
    run_start = time.perf_counter()
    rows, cards = [], []
    for i, path in enumerate(paths, 1):
        rel = path.relative_to(args.input).as_posix()
        ident = f"{i:03d}_{hashlib.sha256(rel.encode()).hexdigest()[:12]}"
        folder = args.output / ident
        try:
            report = process(path, folder, args)
            row = dict(
                image=rel,
                folder=ident,
                status=report["status"],
                page_found=report["page_detection"]["found"],
                page_score=report["page_detection"]["score"],
                clockwise=report["reading_orientation"]["clockwise"],
                orientation_method=report["reading_orientation"]["method"],
                reading_direction_resolved=report["reading_orientation"][
                    "semantic_direction_resolved"
                ],
                seconds=report["seconds"],
                error="",
            )
            links = "".join(
                f'<details><summary>{html.escape(s["title"])}</summary><img loading="lazy" src="{ident}/{s["comparison_file"]}"><p>{html.escape(s["description"] or s["reason"])}</p><a href="{ident}/{s["file"]}">Full-resolution stage</a></details>'
                for s in report["stages"]
            )
            cards.append(
                f'<article><h2>{i}: {html.escape(rel)}</h2><p>{row["status"]} | score {row["page_score"]:.3f} | {row["seconds"]:.2f}s</p><img loading="lazy" src="{ident}/comparison.png"><p><a href="{ident}/all_steps.jpg">All steps in one image</a> · Rotation: {row["clockwise"]}° ({html.escape(row["orientation_method"])})</p>{links}<a href="{ident}/report.json">JSON</a> · <a href="{ident}/final_color.png">Color</a> · <a href="{ident}/final_binary.png">Binary</a></article>'
            )
        except Exception as e:
            row = dict(
                image=rel,
                folder=ident,
                status="error",
                page_found=False,
                page_score=0.0,
                clockwise=0,
                orientation_method="error",
                reading_direction_resolved=False,
                seconds=0.0,
                error=f"{type(e).__name__}: {e}",
            )
            folder.mkdir(parents=True, exist_ok=True)
            save_json(folder / "error.json", row)
            cards.append(
                f"<article><h2>{html.escape(rel)}</h2><p>{html.escape(row['error'])}</p></article>"
            )
        rows.append(row)
        print(
            f"[{i}/{len(paths)}] {row['status']}: {rel[:32]} ({row['seconds']:.2f}s)",
            flush=True,
        )
    with (args.output / "summary.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    elapsed = time.perf_counter() - run_start
    summary = dict(
        images=len(rows),
        processed=sum(r["status"] != "error" for r in rows),
        page_accepted=sum(r["page_found"] for r in rows),
        review_required=sum(r["status"] == "review_required" for r in rows),
        errors=sum(r["status"] == "error" for r in rows),
        orientation_rotated=sum(r["clockwise"] != 0 for r in rows),
        reading_direction_resolved=sum(r["reading_direction_resolved"] for r in rows),
        elapsed_seconds=elapsed,
        mean_seconds=elapsed / len(rows),
        versions=dict(
            python=platform.python_version(),
            opencv=cv2.__version__,
            numpy=np.__version__,
        ),
        settings=dict(
            max_side=args.max_side,
            rotate=args.rotate,
            orientation=args.orientation,
            osd_min_confidence=args.osd_min_confidence,
            tesseract=shutil.which("tesseract"),
            opencv_threads=1,
        ),
        accuracy="Unknown: accepted-page count is coverage, not detection accuracy; no real corner labels used.",
    )
    save_json(args.output / "run_summary.json", summary)
    save_json(
        args.output / "run_manifest.json",
        dict(
            script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            inputs=rows,
        ),
    )
    doc = (
        '<!doctype html><html lang="en"><meta charset="utf-8"><title>Document preprocessing</title><style>body{font:15px system-ui;margin:25px;background:#eee}article{padding:20px;margin:20px 0;background:white}img{max-width:100%;height:auto}details{margin:12px 0;border:1px solid #ddd;padding:10px}summary{cursor:pointer}a{display:inline-block;margin:4px}h2{overflow-wrap:anywhere}</style><h1>Document preprocessing: illustrated results</h1><p>Each document includes a complete workflow image and expandable before/after views. Green corners are accepted; orange proposals are not applied. Acceptance is coverage, not measured accuracy. Curved pages and uncertain reading directions require review.</p><pre>'
        + html.escape(json.dumps(summary, ensure_ascii=False, indent=2))
        + "</pre>"
        + "".join(cards)
        + "</html>"
    )
    (args.output / "index.html").write_text(doc, encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    return 2 if summary["errors"] else 0


if __name__ == "__main__":
    sys.exit(main())
