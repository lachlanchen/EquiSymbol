"""Evidence for horizontal line spacing among visually regular cell grids."""

from __future__ import annotations

import cv2
import numpy as np


def ratio(image):
    """Return row contrast divided by column contrast, or None for sparse/flat pages."""
    a = np.asarray(image.convert("L"))
    h, w = a.shape
    if min(h, w) < 32:
        return None
    if max(h, w) > 1280:
        f = 1280 / max(h, w)
        a = cv2.resize(a, (max(1, round(w * f)), max(1, round(h * f))), interpolation=cv2.INTER_AREA)
        h, w = a.shape
    side = min(h, w)
    if side < 32:
        return None
    d = 2 * max(3, side // 90) + 1
    gray = cv2.GaussianBlur(a, (d, d), 0)
    ink = (cv2.subtract(gray, a) > 17).astype(np.uint8)
    rule = max(27, side // 6) | 1
    for size in ((1, rule), (rule, 1)):
        ink = cv2.subtract(ink, cv2.morphologyEx(ink, cv2.MORPH_OPEN, np.ones(size, np.uint8)))
    if ink.mean() < 0.008:
        return None
    k = max(32, side // 4)
    row = col = 0.0
    # Fractional overlap makes the verdict less sensitive to the window origin.
    for y in np.linspace(0, h - k, max(1, round(2 * h / k) - 1), dtype=int):
        for x in np.linspace(0, w - k, max(1, round(2 * w / k) - 1), dtype=int):
            patch = ink[y : y + k, x : x + k]
            p = patch.mean()
            if p < 0.02:
                continue
            limit = 2 * p + 0.05
            row += min(p, 0.20) * np.minimum(limit, patch.mean(axis=1)).std()
            col += min(p, 0.20) * np.minimum(limit, patch.mean(axis=0)).std()
    return float(row / col) if col > 1e-8 else None
