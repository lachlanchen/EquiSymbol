"""Turn lines of photographed square type into a stream of source rectangles.

All geometry is measured from the pixels. No crop or title is supplied.
The permitted advance range is tuned to 28 pixel print. When a reliable
lattice is absent the caller can use the original point reader.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from math import cos, sin, radians, log

import cv2
import numpy as np
import torch
from PIL import Image

from radial.stream_folio import Glyph, Folio
from . import shape_names as opt, volume
from .gap_decision import han, ARMS

STRIDE = 28
LO = 26
HI = 33
MAX_LINES = 16
MAX_CELLS = 192
POINTS = ("coordinate", "change")
METHODS = ("uniform", *ARMS)
PUNCT = "、。，．？！：；『』「」《》〈〉【】〔〕（）［］～－—…“”‘’·"
BASIC = 0xA000 - 0x4E00


def deskew(grey):
    """Choose the rotation with maximal squared horizontal ink projection."""
    y, x = np.nonzero(grey < 154)
    if len(y) < 40:
        return None
    skip = max(1, len(y) // 12000)
    # Use subpixel bins. Penalize a skew that only aligns quantisation edges.
    h, w = grey.shape
    x = x[::skip].astype(np.float64) - w / 2
    y = y[::skip].astype(np.float64) - h / 2
    best = None
    for i in range(-25, 26):
        angle = 0.12 * i
        a = radians(angle)
        loc = y * cos(a) - x * sin(a) + w + h
        m = loc.astype(np.int32)
        r = loc - m
        f = np.bincount(m, weights=1 - r, minlength=2 * (w + h) + 2)
        f += np.bincount(m + 1, weights=r, minlength=len(f))
        smooth = f[:-2] + 2 * f[1:-1] + f[2:]
        trial = (float(smooth @ smooth), -abs(i), angle)
        if best is None or trial > best:
            best = trial
    angle = best[-1]
    pose = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
    border = int(np.ceil(max(w, h) * 0.06)) + 8
    pose[:, 2] += border
    layer = cv2.warpAffine(
        grey,
        pose,
        (w + 2 * border, h + 2 * border),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=255,
    )
    return layer, cv2.invertAffineTransform(pose), angle


def ribbons(a):
    active = np.flatnonzero((a < 152).any(1))
    if not len(active):
        return []
    return [
        (int(v[0]), int(v[-1]) + 1)
        for v in np.split(active, np.flatnonzero(np.diff(active) > 8) + 1)
        if v[-1] - v[0] >= 7
    ]


def seams(strip):
    """Shortest path between successive valleys. Every visible column is enclosed."""
    fore = strip < 156
    hot = np.flatnonzero(fore.any(0))
    if not len(hot):
        return []
    first, last = int(hot[0]), int(hot[-1]) + 1
    n = strip.shape[1]
    charge = np.maximum(0, 220 - strip.astype(np.float32)).sum(0) / 220.0
    border = np.convolve(charge, [0.05, 0.55, 0.55, 0.05], "full")[1 : n + 2]
    loss = np.full(n + 1, np.inf)
    back = np.full(n + 1, -1, dtype=np.int32)
    low = max(0, first - 23)
    loss[low : first + 1] = 0.0
    # At most eight predecessors per endpoint, no path enumeration.
    distance = np.arange(LO, HI + 1)
    penalty = 0.32 * (distance - STRIDE) ** 2 + 1.6
    top = min(n, last + 23)
    for i in range(max(low + LO, first + 1), top + 1):
        stop = min(HI, i) - LO + 1
        candidates = loss[i - distance[:stop]] + penalty[:stop]
        j = int(candidates.argmin())
        if np.isfinite(candidates[j]):
            loss[i] = candidates[j] + (border[i] if i < last else 0.0)
            back[i] = i - distance[j]
    i = last + int(loss[last : top + 1].argmin())
    if not np.isfinite(loss[i]):
        return []
    cuts = [i]
    while back[i] >= 0:
        i = int(back[i])
        cuts.append(i)
    return cuts[::-1]


def box_at(x, y, undo, size):
    r = np.array(
        [
            [x - 14, y - 18, 1],
            [x + 14, y - 18, 1],
            [x + 14, y + 18, 1],
            [x - 14, y + 18, 1],
        ]
    )
    xy = r @ undo.T
    a = np.maximum(0, np.floor(xy.min(axis=0))).astype(int)
    b = np.minimum(size, np.ceil(xy.max(axis=0))).astype(int)
    if np.any(a >= b):
        raise ValueError("Proposed letter outside source")
    return tuple(map(int, (*a, *b)))


@dataclass(frozen=True)
class Cell:
    row: int
    box: tuple
    name: str | None
    best: float
    rival: float
    serif: bool

    def record(self):
        return asdict(self)


@dataclass(frozen=True)
class Line:
    angle: float
    cells: tuple[Cell, ...]

    def stream(self, image):
        return Folio(
            tuple(Glyph.from_image(image.crop(o.box)).anonymous() for o in self.cells)
        )

    @property
    def positions(self):
        return [i for i, v in enumerate(self.cells) if v.name and han(v.name)]

    @property
    def accepts(self):
        n = len(self.positions)
        return n >= 3 and 5 * n >= 2 * len(self.cells)

    @property
    def serif(self):
        return sum(1 if v.serif else -1 for v in self.cells if v.name) > 0

    def record(self):
        return dict(
            angle=self.angle,
            cells=[o.record() for o in self.cells],
            accepts=self.accepts,
            serif=self.serif,
        )


def dictionary(base, palette):
    extra = sorted({k for k in (*palette.chars, *PUNCT) if k and not volume.han(k)})
    more = list(opt.printed(extra))
    if not more:
        return base
    names, styles, views = zip(*more, strict=True)
    return opt.Alphabet.make(
        (*base.names, *names),
        np.concatenate((base.face, np.asarray(styles))),
        np.concatenate((base.shapes, np.stack(views))),
    )


def component_windows(image):
    if max(image.size) > 2048 or min(image.size) < 18:
        return 0.0, []
    fit = deskew(np.ascontiguousarray(opt.grey(image)))
    if fit is None:
        return 0.0, []
    layer, undo, angle = fit
    segments = ribbons(layer)
    if len(segments) > MAX_LINES:
        return angle, []
    ref = Image.fromarray(layer)
    data = []
    for row, (a, b) in enumerate(segments):
        if b - a < 15 or b - a > 38:
            continue
        edges = seams(layer[a:b])
        y = round((a + b) / 2)
        for left, r in zip(edges, edges[1:]):
            if not np.any(layer[a:b, left:r] < 156):
                continue
            x = round((left + r) / 2)
            view = opt.patch(ref, x, y, opt.PAD)
            data.append((row, x, y, undo, view))
            if len(data) > MAX_CELLS:
                return angle, []
    return angle, data


class Camera:
    def __init__(self, alphabet, device):
        self.library = alphabet
        self.keys = torch.as_tensor(alphabet.keys, device=device)

    @torch.no_grad()
    def nominate(self, parts):
        op = opt.PAD
        horizontal = (-5, -3, -2, -1, 0, 1, 2, 3, 5)
        vertical = (-3, -2, -1, 0, 1, 2, 3)
        probes = np.stack(
            [
                opt.thumbnail(view[op + y : op + y + opt.H, op + x : op + x + opt.W])
                for _, _, _, _, view in parts
                for y in vertical
                for x in horizontal
            ]
        )
        normalized = opt.features(probes)
        queries = torch.as_tensor(normalized, device=self.keys.device)
        size = min(3, len(self.keys))
        names = []
        for block in queries.split(256):
            top = (block @ self.keys.T).topk(size, dim=-1)
            names.append(top.indices.cpu().numpy())
        return [
            np.unique(group) for group in np.concatenate(names).reshape(len(parts), -1)
        ]

    def locate(self, view, ids):
        matches = {}
        for i in ids:
            score = cv2.matchTemplate(
                view, self.library.shapes[i], cv2.TM_CCOEFF_NORMED
            )
            _, best, _, (dx, dy) = cv2.minMaxLoc(score)
            title = self.library.names[i]
            key = (-float(best), int(i), dx - opt.PAD, dy - opt.PAD)
            if title not in matches or key < matches[title]:
                matches[title] = key
        (score, i, x, y), name = min((key, title) for title, key in matches.items())
        rival = max((-k[0] for t, k in matches.items() if t != name), default=0.0)
        ok = (
            i not in self.library.aliases
            and -score >= opt.MIN_SCORE
            and -score - rival >= opt.MIN_GAP
        )
        return (
            -score,
            rival,
            name if ok else None,
            bool(self.library.face[i]),
            x if ok else 0,
            y if ok else 0,
        )

    def read(self, image):
        angle, parts = component_windows(image)
        if not parts:
            return Line(angle, ())
        columns = []
        for (row, x, y, undo, v), ids in zip(parts, self.nominate(parts), strict=True):
            best, rival, name, serif, dx, dy = self.locate(v, ids)
            box = box_at(x + dx, y + dy, undo, image.size)
            columns.append(Cell(row, box, name, best, rival, serif))
        return Line(angle, tuple(columns))


def choose(line, context):
    if not line.accepts:
        return {}
    ids = context.palette.ids
    x = [ids.get(v.name, 0) for v in line.cells]
    costs = context.unexpected([x], [line.serif])
    missed = BASIC - len(context.palette.han)
    if missed <= 0:
        raise ValueError("Inconsistent open mass")
    positions = line.positions
    selected = {}
    for tag in METHODS:
        marks = [
            0.0
            if tag == "uniform"
            else (costs[tag][0][i] + (0.0 if x[i] else log(missed)))
            for i in positions
        ]
        if not np.isfinite(marks).all():
            raise ValueError("Nonfinite subject cost")
        site = positions[int(np.argmax(marks))]
        selected[tag] = dict(
            site=site,
            name=line.cells[site].name,
            scores=marks,
            box=list(line.cells[site].box),
            source="gap",
        )
    return selected
