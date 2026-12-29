"""Look for one requested character in whole printed histories.

A nomination comes from a pointed-at region of a picture. Only an original
rectangle of a matched book page may supply an answer glyph. No assumed page
numbers, title table, Unicode fallback for a missing form or answer generation.
"""

from __future__ import annotations

from collections import defaultdict
from hashlib import sha256
from math import isfinite, fsum
from pathlib import Path

import numpy as np
from PIL import Image
import torch
from torch import nn

from radial.ilm.tokens import Pieces, lexicon
from radial.stream_folio import Folio, png
from equisymbol.visible_reply import Carrier
from equisymbol.visual_dialogue import ink, point_and_read as gaze, print_run
from . import pages, runtime

BASE_PIN = "5876e16c4b7d33b06cb08ebe9df0ed46df2dfb76dcf3c3f7aea91e1ff0def578"
PROBES = 8
LIMIT = 32


class Direction(nn.Module):
    """Context on both sides. The four heads prefer different sight lines."""

    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(96)
        self.qkv = nn.Linear(96, 3 * 96, bias=False)
        self.out = nn.Linear(96, 96, bias=False)
        nn.init.zeros_(self.out.weight)
        positions = torch.arange(gaze.WIDTH // gaze.STEP)
        delta = (positions[None, :] - positions[:, None]).float()
        # Rows look ahead, back, locally or over the whole question.
        costs = torch.stack(
            [
                delta.abs() / 40 + (-delta).relu() / 4,
                delta.abs() / 40 + delta.relu() / 4,
                delta.abs() / 6,
                delta.abs() / 96,
            ]
        )
        self.register_buffer("bias", -costs[None], persistent=False)

    def forward(self, x):
        t = x.transpose(1, 2)
        batch, length, _ = t.shape
        q, k, v = (
            self.qkv(self.norm(t))
            .reshape(batch, length, 3, 4, 24)
            .permute(2, 0, 3, 1, 4)
            .unbind(0)
        )
        y = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=self.bias.to(q)
        )
        return (t + self.out(y.transpose(1, 2).reshape(batch, length, 96))).transpose(
            1, 2
        )


class Focus(nn.Module):
    """Remove the unrelated caption vocabulary when exporting the pointer."""

    def __init__(self, old=None):
        super().__init__()
        old = gaze.Net() if old is None else old
        self.vision = old.vision
        self.context = old.context
        self.head = old.focus
        self.direction = Direction()

    @classmethod
    def continue_from(cls):
        old = gaze.Reader.load(pin=BASE_PIN)
        return cls(old.net).train().requires_grad_(True)

    @classmethod
    def load(cls, path, expected):
        from safetensors.torch import load

        data = Path(path).read_bytes()
        if not expected or sha256(data).hexdigest() != expected:
            raise ValueError("Unexpected history pointer")
        net = cls()
        net.load_state_dict(load(data), strict=True)
        return net.eval().requires_grad_(False)

    def forward(self, x):
        if x.ndim != 3 or x.shape[1:] != (gaze.HEIGHT, gaze.WIDTH):
            raise ValueError("Use a normalized question")
        local = self.context(self.vision(x[:, None].float() / 255).squeeze(2))
        return self.head(self.direction(local)).transpose(1, 2).float()


def picture(value):
    """Use pixels for all routes, including typed questions and saved objects."""
    if isinstance(value, (list, tuple)):
        value = Pieces.native(value)
    if isinstance(value, Pieces):
        value = value.text
    if isinstance(value, str):
        if not value.strip() or len(value) > 160:
            raise ValueError("Give a short question about one character")
        return ink.snapshot(value)
    data = pages.unwrap(value, 160)
    if isinstance(data, Folio):
        return ink.snapshot(data)
    if data.width * data.height > ink.MAX_PIXELS:
        raise ValueError("Use a picture up to 32 megapixels")
    return data


def propose(strip, alphabet, points):
    """Merge repeated readings. Never renormalize away empty or uncertain locations."""
    if points.shape != (gaze.WIDTH // gaze.STEP, 3) or not np.isfinite(points).all():
        raise ValueError("Bad pointer")
    a = points[:, 0].astype(np.float64)
    q = np.exp(a - a.max())
    q /= q.sum()
    mass = defaultdict(list)
    seen = []
    for j in np.argsort(-q, kind="stable")[:PROBES]:
        u = gaze.centre(int(j)) + float(points[j, 1]) * gaze.STEP
        v = 16 + float(points[j, 2]) * gaze.STEP
        item = gaze.read_point(strip, alphabet, u, v)
        weight = float(q[j])
        if item and item["title"] is not None:
            mass[item["title"]].append(weight)
        seen.append(dict(frame=int(j), weight=weight, location=item))
    weights = {k: fsum(ws) for k, ws in mass.items()}
    name = max(weights, key=weights.get, default=None)
    return dict(
        points=seen,
        weights=weights,
        nominated=name if name and weights[name] > 0.5 else None,
    )


def thin_line(strip):
    """Find a stroke too thin for line projection. Keep the physical frame.

    A one- or two-pixel line disappears in the projection filter. When every
    line disappeared, treat the visible box as one region with square
    vertical context. Never invent a region in a blank field.
    """
    if strip.lines:
        return strip
    a = 255 - np.asarray(strip.frame)
    y, x = np.nonzero(a > 116)
    if len(x) < 3:
        return strip
    left, right = max(0, int(x.min()) - 1), min(a.shape[1], int(x.max()) + 2)
    first, last = int(y.min()), int(y.max())
    w = right - left
    height = min(a.shape[0], max(last + 3 - first, min(w, 64), 16))
    top = max(0, min(a.shape[0] - height, (first + last + 1 - height) // 2))
    n = min(gaze.WIDTH - 16, max(1, round(28 * w / height)))
    row = gaze.Region(left, top, w, height, 8, n)
    dst = np.zeros_like(strip.ink)
    dst[2:30, 8 : 8 + n] = np.asarray(
        Image.fromarray(a[top : top + height, left:right]).resize(
            (n, 28), Image.Resampling.BILINEAR
        )
    )
    return gaze.Strip(strip.frame, dst, (row,), strip.shear)


class Pointer:
    def __init__(self, net, alphabet):
        self.net = net.eval()
        self.alphabet = alphabet

    @torch.inference_mode()
    def read(self, query):
        pic = picture(query)
        view = thin_line(gaze.unroll(pic))
        x = torch.from_numpy(view.ink)[None]
        y = self.net(x)
        points = (y if isinstance(y, torch.Tensor) else y[1])[0].cpu().numpy()
        return dict(
            rgb=ink.visual_hash(pic),
            size=list(pic.size),
            **propose(view, self.alphabet, points),
        )


def reduced(names, distribution, limit=LIMIT):
    """A partial table and a coordinatewise upper bound on the omitted cells."""
    if (
        len(names) <= limit
        or limit < 1
        or distribution.shape != (len(names),)
        or not np.isfinite(distribution).all()
        or np.any(distribution < 0)
        or abs(float(distribution.sum()) - 1) > 1e-9
    ):
        raise ValueError("Invalid column posterior")
    keep = np.argsort(-distribution, kind="stable")[: limit + 1]
    return dict(
        probability={names[i]: float(distribution[i]) for i in keep[:-1]},
        ceiling=float(distribution[keep[-1]]),
    )


def _scaled(values):
    """Lift to a common integer scale without a floating-point sum or product."""
    raw = [x.as_integer_ratio() for x in values]
    scale = max((b for _, b in raw), default=1)
    return scale, [num * (scale // den) for num, den in raw]


def _weights(row, labels):
    p = row["probability"]
    m = row["ceiling"]
    if (
        len(p) > LIMIT
        or len(p) >= labels
        or not p
        or any(not isinstance(k, str) or not k for k in p)
        or any(
            not isinstance(v, (int, float)) or not isfinite(v) or not 0 <= m <= v <= 1
            for v in p.values()
        )
        or fsum(p.values()) > 1 + 1e-9
        or fsum(p.values()) + (labels - len(p)) * m < 1 - 1e-9
    ):
        raise ValueError("Invalid reduced column")
    return list(p.values()) + [m]


class Directory:
    """The service needs the sparse optical scores and addresses alone.

    Every rival's missing terms get its ceiling. Because these scores are
    functions of recorded binary fractions, the final comparison is exact.
    """

    def __init__(self, rows, labels):
        if labels < 2:
            raise ValueError("Invalid repertoire")
        self.labels = labels
        self.pages = []
        self.other = []
        self.matches = defaultdict(list)
        rows = tuple(rows)
        all_values = []
        for row in rows:
            all_values.extend(_weights(row, labels))
        self.scale, values = _scaled(all_values)
        it = iter(values)
        for n, row in enumerate(rows):
            self.pages.append((row["edition"], int(row["page"])))
            for ch in row["probability"]:
                self.matches[ch].append((n, next(it)))
            self.other.append(next(it))
        if len(set(self.pages)) != len(self.pages) or any(i < 1 for _, i in self.pages):
            raise ValueError("Repeated page address")

    def bounds(self, q):
        if (
            len(q) > PROBES
            or any(
                not isinstance(p, (int, float)) or not isfinite(p) or not 0 <= p <= 1
                for p in q.values()
            )
            or fsum(q.values()) > 1 + 1e-9
        ):
            raise ValueError("Invalid optical weights")
        unit, values = _scaled(q.values())
        full = sum(values)
        lower = [0] * len(self.pages)
        unused = [full] * len(lower)
        for c, mass in zip(q, values, strict=True):
            for k, p in self.matches.get(c, ()):
                lower[k] += p * mass
                unused[k] -= mass
        upper = [
            p + rest * m for p, rest, m in zip(lower, unused, self.other, strict=True)
        ]
        return unit * self.scale, full * self.scale, lower, upper

    def rank(self, request, edition=None):
        q = request["weights"]
        scale, used, lower, upper = self.bounds(q)
        ranked = [
            j
            for j, (key, _) in enumerate(self.pages)
            if edition is None or key == edition
        ]
        ranked.sort(key=lambda j: -lower[j])
        choice = ranked[0] if ranked else None
        rival = max((upper[j] for j in ranked[1:]), default=0)
        top = lower[choice] if ranked else 0
        name = max(q, key=q.get, default=None)
        if not name or q[name] <= 0.5:
            status = "unclear_question"
        elif top * self.labels <= used:
            status = "no_column"
        elif top <= rival:
            status = "ambiguous"
        else:
            status = "ready"

        def item(k):
            a, p = self.pages[k]
            return dict(
                edition=a, page=p, lower=lower[k] / scale, upper=upper[k] / scale
            )

        return dict(
            status=status,
            answer=item(choice) if status == "ready" else None,
            rival=rival / scale,
            uniform=used / (scale * self.labels),
            top=[item(k) for k in ranked[:5] if lower[k] > 0],
        )


def column(leaf):
    return Folio(tuple(it.original.anonymous() for it in leaf.items))


def manuscript(doc, n):
    """An addressed upright scan without the PDF text layer."""
    import fitz

    if not isinstance(n, int) or isinstance(n, bool) or n < 1 or n > len(doc):
        raise ValueError("Page outside history")
    page = doc[n - 1]
    scale = 1100 / page.rect.width
    pix = page.get_pixmap(matrix=fitz.Matrix(scale, scale), colorspace=fitz.csGRAY)
    if pix.width * pix.height > ink.MAX_PIXELS:
        raise ValueError("Oversized history page")
    return Image.frombytes("L", (pix.width, pix.height), pix.samples)


def observe(camera, page):
    from equisymbol.visual_dialogue.plates import unturn

    leaf = camera.read(png(page))
    locations = []
    for it in leaf.items:
        box = unturn(it.original.box, leaf.plane.size, leaf.turns)
        locations.append(
            dict(
                box=box,
                sha=it.original.digest,
                label=it.reading,
                strip=it.strip.box if it.strip is not None else None,
            )
        )
    record = dict(
        status=leaf.status,
        turns=int(leaf.turns),
        items=locations,
        key=column(leaf).fingerprint,
        raster=pages.identity(page),
    )
    return leaf, record


def export(leaf, record, request, result):
    """Encode source pixels only. The caption predictions remain separate."""
    if (
        leaf.status != "ready"
        or record["status"] != "ready"
        or result["status"] != "ready"
    ):
        raise ValueError("No history to export")
    cells = column(leaf)
    if cells.fingerprint != record["key"] or not cells.cells:
        raise ValueError("Column changed")
    payload = Carrier.make(lexicon(), cells)
    visual, boxes = print_run.proof(cells)
    data = {"history.eqg": payload.payload, "history.png": png(visual)}
    runtime.verify(data["history.eqg"], data["history.png"], boxes, cells)
    for n, item in enumerate(leaf.items):
        data[f"drawing-{n}.png"] = png(item.original.original())
        if item.strip is not None:
            data[f"label-{n}.png"] = png(item.strip.original())
    return runtime.Envelope(
        dict(
            format="EquiSymbol/BookHistory/1",
            request=request,
            source=record,
            selection=result,
            boxes=[list(box) for box in boxes],
            sha256={k: pages.sha(v) for k, v in data.items()},
        ),
        data,
    )
