"""Dense votes for the bounds of a drawing in typeset lines.

Return half-open rectangles in upright source coordinates. Each voting
site predicts distances to the four edges and a quality estimate. The
spelling of a character, its script and its byte value are never provided.
"""

from __future__ import annotations
import hashlib
from pathlib import Path
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from .stream_inline import Heat, Unit, STRIDE, Mark, adjust, MAX_PREDICTIONS, iou, extract
from .stream_print import grayscale

RIM = 16
TILE = 768
BORDER = 96
FLOOR = 0.08


class Votes(nn.Module):
    def __init__(self):
        super().__init__()
        self.local = Heat().local
        # Keep the phases of antialiasing and dark pixels at a 4px stride.
        self.texture = nn.Sequential(nn.PixelUnshuffle(4), Unit(32, 16), Unit(16, 16))
        self.delta = nn.Sequential(Unit(48, 32), Unit(32, 32))
        self.predict = nn.Conv2d(32, 6, 1)
        with torch.no_grad():
            self.predict.bias[0] = -3.0

    def forward(self, x):
        features = self.local(x)
        y = self.texture(torch.cat([x, x * (4 - 4 * x)], dim=1))
        z = features + self.delta(torch.cat([features, y], dim=1))
        out = self.predict(z)
        return out[:, 0], out[:, 1], 16.0 * F.softplus(out[:, 2:])


def consensus(sites, boxes, confidence, hard, *, limit=MAX_PREDICTIONS):
    """Pool spatially compatible votes. Disjoint neighbouring marks retain their pixels."""
    if not len(sites):
        return ()
    order = np.argsort(-confidence, kind="stable")
    sites, boxes, p = sites[order], boxes[order], confidence[order]
    alive = np.ones(len(sites), bool)
    h, w = hard.shape
    boxes = np.clip(boxes, 0, (w, h, w, h))
    proposals = []
    support = {}
    lookup = {}
    for k, (u, v) in enumerate(sites):
        lookup.setdefault((int(u) // 64, int(v) // 64), []).append(k)
    for k in range(len(sites)):
        if not alive[k]:
            continue
        a, b, r, s = boxes[k]
        entries = [
            i
            for j in range(int(a) // 64, int(r) // 64 + 1)
            for span in range(int(b) // 64, int(s) // 64 + 1)
            for i in lookup.get((j, span), ())
            if alive[i]
        ]
        if not entries:
            alive[k] = False
            continue
        sel = np.array(entries)
        x, y = sites[sel].T
        same = (x >= a) & (x <= r) & (y >= b) & (y <= s)
        left, top, right, bottom = boxes[sel].T
        common = np.maximum(0, np.minimum(right, r) - np.maximum(left, a)) * np.maximum(
            0, np.minimum(bottom, s) - np.maximum(top, b)
        )
        total = (r - a) * (s - b) + (right - left) * (bottom - top) - common
        overlap = common / np.maximum(1, total)
        ids = sel[same & (overlap >= 0.35)]
        alive[k] = False
        if not ids.size:
            continue
        alive[ids] = False
        # One location is enough to keep a narrow stroke. Larger votes should
        # also be supported by a substantial fraction of their footprint.
        weights = p[ids] ** 2
        average = np.average(boxes[ids], axis=0, weights=weights)
        box = adjust(average, hard)
        if box is None:
            continue
        u, v, q, t = average
        area = max(1, (q - u) * (t - v) / (STRIDE * STRIDE))
        reliability = min(1, len(ids) / area)
        score = float(
            p[ids].max() ** 0.55
            * np.average(p[ids], weights=weights) ** 0.45
            * (0.55 + 0.45 * reliability)
        )
        mark = Mark(box, min(1.0, score))
        proposals.append(mark)
        # Prefer multiple independent sites over a lone nested fragment in
        # a conflict. Keep the confidence of isolated narrow strokes intact.
        support[mark] = max(support.get(mark, 1), min(4, len(ids)) ** 0.4)
        if len(proposals) >= limit * 2:
            break
    return suppress(proposals, limit, support)


def suppress(marks, limit, support=None):
    if support is None:
        support = {}
    out = []
    grid = {}
    for mark in sorted(marks, key=lambda m: -m.probability * support.get(m, 1)):
        a, b, r, s = mark.box
        bins = [
            (j, span)
            for j in range(a // 64, (r - 1) // 64 + 1)
            for span in range(b // 64, (s - 1) // 64 + 1)
        ]
        if any(conflict(mark.box, other) for key in bins for other in grid.get(key, ())):
            continue
        out.append(mark)
        if len(out) >= limit:
            break
        for key in bins:
            grid.setdefault(key, []).append(mark.box)
    return tuple(out)


def conflict(first, second):
    a, b, x, y = first
    c, d, u, v = second
    same = max(0, min(x, u) - max(a, c)) * max(0, min(y, v) - max(b, d))
    return bool(
        same and (iou(first, second) > 0.25 or 2 * same >= min((x - a) * (y - b), (u - c) * (v - d)))
    )


class Regions:
    def __init__(self, net, threshold):
        if not 0 <= threshold <= 1:
            raise ValueError("invalid print threshold")
        self.net = net.eval()
        self.threshold = threshold

    @classmethod
    def load(cls, file, *, expected, threshold, device="cpu"):
        from safetensors.torch import load

        raw = Path(file).read_bytes()
        if not expected or hashlib.sha256(raw).hexdigest() != expected:
            raise ValueError("region weights")
        net = Votes()
        net.load_state_dict(load(raw), strict=True)
        return cls(net.to(device), threshold)

    @torch.inference_mode()
    def block(self, raw):
        h, w = raw.shape
        a = np.pad(1 - raw.astype("f") / 255, ((RIM, RIM + (-h) % 4), (RIM, RIM + (-w) % 4)))
        image = torch.from_numpy(a)[None, None].to(next(self.net.parameters()).device)
        edges, quality, dist = self.net(image)
        pr = edges[0].sigmoid()
        y, x = (pr >= FLOOR).nonzero(as_tuple=True)
        if not len(y):
            return ()
        p = pr[y, x] * quality[0, y, x].sigmoid().sqrt()
        # Bound scratch independently of page size and content.
        if len(y) > 24576:
            k = torch.argsort(p, descending=True, stable=True)[:24576]
            y, x, p = y[k], x[k], p[k]
        delta = dist[0, :, y, x].T.clamp(min=0.1, max=112)
        xy = torch.stack([x, y], dim=1).float() * STRIDE + (STRIDE / 2 - RIM)
        box = xy.repeat(1, 2) + delta * xy.new_tensor([-1, -1, 1, 1])
        inside = ((xy >= 0) & (xy < xy.new_tensor([w, h]))).all(1)
        return consensus(
            xy[inside].cpu().numpy(), box[inside].cpu().numpy(), p[inside].cpu().numpy(), raw < 180
        )

    def propose(self, image):
        raw = grayscale(image)
        h, w = raw.shape
        parts = []
        for y in range(0, h, TILE):
            for x in range(0, w, TILE):
                u, v = max(0, x - BORDER), max(0, y - BORDER)
                block = raw[v : y + TILE + BORDER, u : x + TILE + BORDER]
                for m in self.block(block):
                    span, t, r, b = m.box
                    if x <= u + (span + r) / 2 < x + TILE and y <= v + (t + b) / 2 < y + TILE:
                        parts.append(Mark((span + u, t + v, r + u, b + v), m.probability))
        return suppress(parts, MAX_PREDICTIONS)

    def candidates(self, image, *, floor=None):
        threshold = self.threshold if floor is None else floor
        if not 0 <= threshold <= 1:
            raise ValueError("threshold outside unit interval")
        return tuple(m for m in self.propose(image) if m.probability >= threshold)

    def __call__(self, image):
        return extract(image, self.candidates(image))
