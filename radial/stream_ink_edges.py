"""Keep a learned choice of entry while charging for cuts through visible strokes."""

from __future__ import annotations

import itertools

import numpy as np

DISTANCES = (0, 2, 4, 6, 8, 12)
RULES = tuple(sorted(itertools.product(DISTANCES, DISTANCES, (8, 16), (1, 4, 16, 64))))
PADS = tuple((i, j, 0, 0) for i, j in itertools.product(DISTANCES, repeat=2))


def pixels(d, height):
    """Round to nearest pixel, half up. Nonzero radii are at least one."""
    return max(int(d > 0), (d * height + 512) // 1024)


def _minima(patch, edge, sign, limit, height, parameters):
    # First coordinate runs perpendicular to this edge, over the full page.
    # A coordinate k is the cut between pixel k-1 and k.
    n, width = patch.shape
    a, b = (0, limit) if sign < 0 else (limit + 1, n)
    cache = {}
    ans = {}
    for pad, radius, weight in parameters:
        pivot = min(b, max(a, edge + sign * pixels(pad, height)))
        if not radius:
            ans[pad, radius, weight] = pivot
            continue
        r = pixels(radius, height)
        start, end = max(a, pivot - r), min(b, pivot + r)
        if (pivot, r) not in cache:
            k = np.arange(start, end + 1, dtype=np.int64)
            # Outside the image is white. A single dark pixel up against
            # the page limit still contributes to the one-sided term.
            past = patch[np.maximum(k - 1, 0)] & (k > 0)[:, None]
            u = patch[np.minimum(k, n - 1)] & (k < n)[:, None]
            cuts = np.sum(past | u, axis=1) + 2 * np.sum(past & u, axis=1)
            d = np.abs(k - pivot)
            cache[pivot, r] = k, d, d * d * width, cuts * r * r
        k, d, distance, charge = cache[pivot, r]
        j = np.lexsort((k, d, distance + weight * charge))[0]
        ans[pad, radius, weight] = int(k[j])
    return ans


def sweep(dark, box, rules=PADS + RULES):
    """Every requested rule returns one rectangle, in the order requested."""
    if dark.ndim != 2 or dark.dtype != np.bool_:
        raise ValueError("Expected one binary ink plane")
    h, w = dark.shape
    x, y, z, t = map(int, box)
    if not (0 <= x < z <= w and 0 <= y < t <= h):
        raise ValueError("Invalid source rectangle")
    rules = tuple(rules)
    params = [{(v[i], v[2], v[3]) for v in rules} for i in range(2)]
    v = dark[y:t].T
    u = dark[:, x:z]
    left = _minima(v, x, -1, (x + z) // 2, h, params[0])
    right = _minima(v, z, 1, (x + z) // 2, h, params[0])
    top = _minima(u, y, -1, (y + t) // 2, h, params[1])
    bottom = _minima(u, t, 1, (y + t) // 2, h, params[1])
    return [
        (left[i, r, weight], top[j, r, weight], right[i, r, weight], bottom[j, r, weight])
        for i, j, r, weight in rules
    ]


def refit(image, box, rule):
    """Apply to the original grayscale page. Never interpolates the selected region."""
    rule = tuple(rule)
    if rule not in PADS and rule not in RULES:
        raise ValueError("Unknown edge setting")
    return sweep(np.asarray(image) < 160, box, [rule])[0]
