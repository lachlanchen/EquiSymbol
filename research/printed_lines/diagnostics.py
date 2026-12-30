"""Location checks run on a closed reading. Centers and boxes share device coordinates."""

from collections import Counter
from rapidfuzz.distance import Levenshtein
import numpy as np
from equisymbol import line_capture as lc
from research.paper_on_desk.mapping import GRID
from .study import c


def absolute(area, rect):
    x, y, _, _ = area
    return [x + rect[0], y + rect[1], x + rect[2], y + rect[3]]


def inside(rect, point):
    x, y, r, b = rect
    return x <= point[0] < r and y <= point[1] < b


def normalized(v):
    return "".join(c.lower() for c in v if c.isascii() and c.isalnum())


def written(plane, rect):
    edges = [p * GRID for p in rect]
    values = [
        (point[0], i, point[1], ch)
        for i, (ch, point) in enumerate(
            zip(plane.normalized, plane.centers, strict=True)
        )
        if point is not None and ch.isascii() and ch.isalnum() and inside(edges, point)
    ]
    if len(values) < 20 or len({x for x, i, y, ch in values}) < 15:
        return
    lo, hi = np.quantile([v[2] for v in values], [0.05, 0.95])
    if hi - lo > (edges[3] - edges[1]) / 2:
        return
    return normalized(t[-1] for t in sorted(values))


def named(cuts, names=None):
    if names is None:
        names = lc.symbols()[2]
    return normalized(names[k] for _, _, _, _, k, _ in cuts if k >= 0)


def select(rect, cuts):
    return sorted(
        [
            row
            for row in cuts
            if inside(rect, ((row[0] + row[2]) / 2, (row[1] + row[3]) / 2))
        ],
        key=lambda r: r[0] + r[2],
    )


def summarize(targets, rows):
    m = Counter()
    examples = []
    for target, raw in zip(targets, rows, strict=True):
        op = Levenshtein.editops(target, raw)
        m.update(v.tag for v in op)
        m["edits"] += len(op)
        m["exact"] += int(not op)
        m["empty"] += int(not raw)
        m["target"] += len(target)
        m["actual"] += len(raw)
        m["rows"] += 1
        examples.append(
            [c.digest(target), c.digest(raw), len(target), len(raw), len(op)]
        )
    return dict(counts=dict(m), examples=examples)
