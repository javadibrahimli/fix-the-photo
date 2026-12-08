from __future__ import annotations

import csv
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from ..imaging import as_rgb, quarter_turn, small, write
from .cues import axis_orientation, cascade_orientation
from .evidence import text_evidence


def parse_osd(output: str) -> dict[str, Any] | None:
    values = dict(re.findall(r"^([^:\n]+):\s*(.+)$", output, re.MULTILINE))
    if "Rotate" not in values or "Orientation confidence" not in values:
        return None
    return dict(
        clockwise=int(values["Rotate"]) % 360,
        confidence=float(values["Orientation confidence"]),
        script=values.get("Script", "unknown"),
    )


def score_ocr_tsv(output: str) -> dict[str, Any]:
    score, tokens, alpha_chars, numeric_chars = 0.0, 0, 0, 0
    for row in csv.DictReader(output.splitlines(), delimiter="\t"):
        if row.get("level") != "5":
            continue
        try:
            confidence = float(row.get("conf", "-1"))
        except ValueError:
            continue
        text = (row.get("text") or "").strip()
        alnum = "".join(c for c in text if c.isalnum())
        if confidence < 55 or len(alnum) < 2 or len(alnum) / max(1, len(text)) < 0.65:
            continue
        alphabetic = sum(c.isalpha() for c in alnum)
        digits = sum(c.isdigit() for c in alnum)
        score += min(len(alnum), 12) * (confidence / 100) ** 2
        tokens += 1
        alpha_chars += alphabetic
        numeric_chars += digits
    return dict(score=score, tokens=tokens, alpha_chars=alpha_chars, numeric_chars=numeric_chars)


def ocr_orientation(im: np.ndarray, executable: str) -> dict[str, Any]:
    probe = small(im, 1400)
    _, _, stats = text_evidence(probe)
    char_height = float(np.median(np.maximum(stats[:, 2], stats[:, 3]))) if len(stats) else 14.0
    # Interpolation helps the installed reader on tiny labels; it adds no detail.
    factor = min(3.0, max(1.0, 24 / max(char_height, 3)), 2000 / max(probe.shape[:2]))
    if factor > 1.05:
        probe = cv2.resize(probe, None, fx=factor, fy=factor, interpolation=cv2.INTER_CUBIC)
    gray = cv2.cvtColor(probe, cv2.COLOR_BGR2GRAY)
    scores = []
    with tempfile.TemporaryDirectory(prefix="document-direction-") as temp:
        file = (Path(temp) / "probe.png").resolve()
        for clockwise in [0, 90, 180, 270]:
            rotated, _ = quarter_turn(gray, clockwise)
            write(file, rotated)
            try:
                run = subprocess.run(
                    [
                        executable,
                        str(file),
                        "stdout",
                        "-l",
                        "eng",
                        "--oem",
                        "1",
                        "--psm",
                        "11",
                        "--dpi",
                        "150",
                        "tsv",
                    ],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=5,
                    env=dict(os.environ, OMP_THREAD_LIMIT="1"),
                )
                evidence = (
                    score_ocr_tsv(run.stdout)
                    if run.returncode == 0
                    else dict(score=0.0, tokens=0, alpha_chars=0, numeric_chars=0)
                )
                scores.append(dict(clockwise=clockwise, returncode=run.returncode, **evidence))
            except subprocess.TimeoutExpired:
                scores.append(
                    dict(
                        clockwise=clockwise,
                        score=0.0,
                        tokens=0,
                        alpha_chars=0,
                        numeric_chars=0,
                        timeout=True,
                    )
                )
    scores.sort(key=lambda c: -c["score"])
    best, second = scores[:2]
    ratio = (best["score"] + 1) / (second["score"] + 1)
    accepted = (
        best["tokens"] >= 5
        and best["score"] >= 12
        and ratio >= 1.5
        and (best["alpha_chars"] >= 12 or best["numeric_chars"] >= 18)
    )
    return dict(
        accepted=bool(accepted),
        clockwise=best["clockwise"],
        candidates=scores,
        winner_ratio=ratio,
        method="tesseract_four_rotation_readability",
        text_retained=False,
        reason="readability_margin_accepted"
        if accepted
        else "insufficient_or_competing_text_evidence",
    )


def reading_orientation(
    im: np.ndarray, mode: str = "auto", min_confidence: float = 15.0
) -> dict[str, Any]:
    axis = axis_orientation(im)
    result = dict(
        method="none",
        clockwise=0,
        semantic_direction_resolved=False,
        axis=axis,
        reason="orientation_disabled" if mode == "off" else "no_reliable_semantic_evidence",
    )
    if mode == "off":
        return result
    executable = shutil.which("tesseract")
    if mode in ("auto", "osd") and executable:
        try:
            # OSD accepts a filename reliably; stdin handling differs by Tesseract build.
            with tempfile.TemporaryDirectory(prefix="document-osd-") as temp:
                file = Path(temp) / "orientation.png"
                write(file, small(im, 1800))
                env = dict(os.environ, OMP_THREAD_LIMIT="1")
                run = subprocess.run(
                    [
                        executable,
                        str(file.resolve()),
                        "stdout",
                        "--psm",
                        "0",
                        "-l",
                        "osd",
                        "--dpi",
                        "150",
                    ],
                    capture_output=True,
                    text=True,
                    errors="replace",
                    timeout=8,
                    env=env,
                )
            parsed = parse_osd(run.stdout)
            result["osd"] = dict(
                available=True,
                returncode=run.returncode,
                result=parsed,
                diagnostic=run.stderr[-350:],
                minimum_confidence=min_confidence,
            )
            if run.returncode == 0 and parsed and parsed["confidence"] >= min_confidence:
                result.update(
                    method="tesseract_osd",
                    clockwise=parsed["clockwise"],
                    semantic_direction_resolved=True,
                    reason="osd_confidence_accepted",
                )
                return result
        except (OSError, subprocess.TimeoutExpired) as e:
            result["osd"] = dict(available=True, diagnostic=str(e))
    elif mode in ("auto", "osd"):
        result["osd"] = dict(
            available=False,
            diagnostic="tesseract executable not installed; no download attempted",
        )
    if mode == "auto" and executable and axis["components"] >= 30:
        try:
            evidence = ocr_orientation(im, executable)
            result["readability"] = evidence
            if evidence["accepted"]:
                result.update(
                    method=evidence["method"],
                    clockwise=evidence["clockwise"],
                    semantic_direction_resolved=True,
                    reason=evidence["reason"],
                )
                return result
        except OSError as e:
            result["readability"] = dict(accepted=False, diagnostic=str(e))
    classical = cascade_orientation(im, axis_hint=axis)
    result["classical"] = {k: v for k, v in classical.items() if k != "direction"}
    result["classical"]["direction_used"] = classical["direction"]["used"]
    if classical["resolved"]:
        result.update(
            method="classical_text_direction",
            clockwise=classical["clockwise"],
            semantic_direction_resolved=True,
            reason=classical["reason"],
        )
    elif axis["accepted"]:
        # Do not silently choose between upright and upside down text.
        # Expose both candidates without choosing a potentially upside-down result.
        result["possible_clockwise_rotations"] = [90, 270]
        result.update(
            method=axis["method"],
            clockwise=0,
            reason="vertical_axis_detected_semantic_direction_unresolved",
        )
    return result


def reading_orient_rgb(
    image: np.ndarray, info: dict | None = None, *, orientation_mode: str = "geometry"
) -> np.ndarray:
    image = as_rgb(image)
    if orientation_mode not in ("auto", "geometry"):
        raise ValueError("Unsupported orientation mode")
    result = reading_orientation(
        cv2.cvtColor(image, cv2.COLOR_RGB2BGR), mode=orientation_mode
    )
    classical = result.get("classical", {})
    if info is not None:
        info["orientation"] = dict(
            clockwise=result["clockwise"],
            reason=result["reason"],
            method=result["method"],
            semantic_direction_resolved=result["semantic_direction_resolved"],
            cue=classical.get("cue"),
            vertical_axis=classical.get(
                "vertical_axis", result["axis"]["clockwise"] == 90
            ),
            direction_score=classical.get("direction_score", 0.0),
            punctuation=classical.get("punctuation", [0, 0]),
            bars=classical.get("bars"),
            axis_hint_used=classical.get("axis_hint_used", False),
        )
    if not result["clockwise"]:
        if info is not None:
            info["skipped"] = result["reason"]
        return image
    rotated, _ = quarter_turn(image, result["clockwise"])
    return rotated
