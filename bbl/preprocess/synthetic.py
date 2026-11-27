"""Synthetic test pages (procedurally drawn; no dataset material)."""

import cv2
import numpy as np


def create_demo_page() -> np.ndarray:
    """An original procedural chart-and-table page; no dataset material."""
    page = np.full((900, 650, 3), 245, np.uint8)
    cv2.putText(page, "DOCUMENT SCAN EXAMPLE", (38, 58), 0, 0.85, (35, 35, 35), 2, cv2.LINE_AA)
    cv2.putText(
        page,
        "Classical geometry and document preprocessing",
        (38, 92),
        0,
        0.53,
        (60, 60, 60),
        1,
        cv2.LINE_AA,
    )
    for i, value in enumerate([42, 67, 51, 83, 60, 74]):
        x = 76 + i * 84
        top = 390 - value * 3
        cv2.rectangle(page, (x, top), (x + 43, 390), (155, 100 + i * 9, 30), -1)
        cv2.putText(page, str(value), (x + 2, top - 12), 0, 0.52, (40, 40, 40), 1, cv2.LINE_AA)
        cv2.putText(page, str(2021 + i), (x - 3, 418), 0, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
    cv2.line(page, (56, 390), (602, 390), (70, 70, 70), 1)
    cv2.putText(
        page,
        "Yearly measurements (illustrative values)",
        (38, 460),
        0,
        0.57,
        (40, 40, 40),
        1,
        cv2.LINE_AA,
    )
    for i, line in enumerate(
        [
            "A straight page supports reliable reading.",
            "Preserve the chart colors and numerical labels.",
            "Apply only the corrections supported by evidence.",
            "Keep uncertain geometry available for review.",
        ]
    ):
        cv2.putText(page, line, (38, 505 + i * 33), 0, 0.57, (40, 40, 40), 1, cv2.LINE_AA)
    for y in range(670, 832, 40):
        cv2.line(page, (38, y), (610, y), (100, 100, 100), 1)
    for x in [38, 220, 420, 610]:
        cv2.line(page, (x, 670), (x, 830), (100, 100, 100), 1)
    for j, line in enumerate(
        [
            "Item          Value          Status",
            "Sample A      42.50          Ready",
            "Sample B      67.25          Ready",
            "Sample C      51.75          Ready",
        ]
    ):
        cv2.putText(page, line, (48, 697 + j * 40), 0, 0.50, (35, 35, 35), 1, cv2.LINE_AA)
    return page
