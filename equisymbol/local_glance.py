"""Revisit uncertain Chinese signs on a continuous printed page.

The second encoder sees the original pixels only at addresses where a
bounded opinion can alter the earlier reading. A new name never moves a cut.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from time import perf_counter
import json

import numpy as np
import torch
from torch.nn import functional as F
from safetensors.torch import load
from radial.stream_brush import Brush, SCALE, tile
from . import side_camera as side
from .chain_camera import Camera as First, pc, segments
from .visual_grid import EXT, ROWS, COLS, N

UNIT = side.UNIT
CAP = 10 * UNIT
STEPS = tuple(range(17))
MODES = ("dense", "look", "shift")


@dataclass(frozen=True)
class Seat:
    """The winner is a grid index. A strict loss smaller than CAP can be repaid."""

    at: int
    near: np.ndarray
    gap: np.ndarray

    @classmethod
    def choose(cls, prices, local):
        i = int(prices.argmin())
        if prices[i] == prices[local]:
            i = int(local)
        gap = prices - prices[i]
        return cls(
            i,
            np.flatnonzero(gap < CAP).astype(np.int32),
            gap.astype(np.int32, copy=False),
        )

    def add(self, shortfall, step, *, full=False):
        if step not in STEPS:
            raise ValueError("Untrained reading scale")
        if not step or shortfall is None:
            return self.at
        if full:
            costs = self.gap + penalty(shortfall, step)
            best = int(costs.argmin())
            return self.at if costs[self.at] == costs[best] else best
        if len(self.near) == 1:
            return self.at
        prices = self.gap[self.near] + penalty(shortfall[self.near], step)
        i = int(prices.argmin())
        return (
            self.at
            if prices[i] == prices[self.near.searchsorted(self.at)]
            else int(self.near[i])
        )


def penalty(difference, step):
    """Inputs are in nats, and +infinity is a missing prototype."""
    if step == 0:
        return np.zeros_like(difference, dtype=np.int32)
    return np.rint(
        np.minimum(CAP, np.multiply(difference, step * (UNIT // 8), dtype=np.float64))
    ).astype(np.int32)


def layer(source, axes, logits, hole):
    """Use wider optical deficits than Dense, but exactly its local winner."""
    local = side.choose(source, axes, logits, hole)
    fields = []
    for labels, scores in zip(np.divmod(source, COLS), axes, strict=True):
        high = scores[np.arange(len(source)), labels, None]
        fields.append(np.rint(np.clip(high - scores, 0, 18) * UNIT).astype(np.int32))
    # Dense can pay at most 6 nats at the observed label. A second look
    # contributes at most 10. Clipping optical deficits at 18 cannot win.
    for i, (r, c) in enumerate(zip(*fields, strict=True)):
        ctx = logits[i]
        other = np.rint(np.minimum(6.0, ctx.max() - ctx) * UNIT).astype(np.int32)
        prices = (r[:, None] + c[None, :]).ravel() + other
        prices[hole] = 40 * UNIT
        seat = Seat.choose(prices, source[i])
        if seat.at != local[i]:
            raise ArithmeticError("Original line reading changed")
        yield seat


class Glass:
    def __init__(self, net, names, camera):
        if len(set(names)) != len(names) or len(names) != len(net.names):
            raise ValueError("Ambiguous prototypes")
        lookup = {a: i for i, a in enumerate(names)}
        letters = [
            camera.keys[v] if v >= 0 else None for v in camera.register_ids[EXT:]
        ]
        left = [
            (k, lookup[v])
            for k, v in enumerate(letters)
            if v is not None and v in lookup
        ]
        self.addresses = np.asarray([k for k, _ in left], dtype=np.int32)
        self.support = np.zeros(N, bool)
        self.support[self.addresses] = True
        self.net = net
        self.templates = F.normalize(net.names.detach()[[j for _, j in left]], dim=1)
        if not len(left) or len(letters) != N or len(self.support) != ROWS * COLS:
            raise ValueError("Missing shared alphabet")

    @classmethod
    def load(cls, path, pin, camera):
        path = Path(path)

        def checked(p, h):
            raw = p.read_bytes()
            if sha256(raw).hexdigest() != h:
                raise ValueError("Changed shape bank")
            return raw

        r = json.loads(checked(path, pin))
        names = json.loads(
            checked(path.with_name("names.json"), r["files"]["names.json"])
        )
        net = Brush(len(names), r["width"])
        net.load_state_dict(
            load(
                checked(
                    path.with_name("encoder.safetensors"),
                    r["files"]["encoder.safetensors"],
                )
            ),
            strict=True,
        )
        net.requires_grad_(False).eval().to(memory_format=torch.channels_last)
        return cls(net, names, camera)

    @torch.inference_mode()
    def costs(self, images):
        out = []
        for i in range(0, len(images), 96):
            x = (
                torch.from_numpy(np.stack(images[i : i + 96])).float().unsqueeze(1)
                / 255.0
            )
            features, _ = self.net.features(
                x.contiguous(memory_format=torch.channels_last)
            )
            dots = (
                SCALE * F.linear(F.normalize(features, dim=1), self.templates)
            ).numpy()
            if not np.isfinite(dots).all():
                raise ArithmeticError("Invalid shape scores")
            offsets = np.full((len(x), N), np.inf, np.float32)
            offsets[:, self.addresses] = dots.max(1, keepdims=True) - dots
            out.extend(offsets)
        return out


def rotate(observations):
    return observations[1:] + observations[:1]


@dataclass
class Field:
    ink: np.ndarray
    lines: list
    codes: np.ndarray
    cuts: list
    seats: dict
    faces: dict

    def read(self, step, mode, *, check=False):
        if mode not in MODES:
            raise ValueError("Unknown reading")
        out = self.codes.copy()
        if mode != "dense":
            keys = list(self.faces)
            for i, k in zip(
                keys, keys if mode == "look" else rotate(keys), strict=True
            ):
                seat = self.seats[i]
                name = seat.add(self.faces[k], step)
                if check and name != seat.add(self.faces[k], step, full=True):
                    raise ArithmeticError("Bounded search changed a character")
                out[i] = EXT + name
        return out

    def pack(self, image, camera, ids):
        packed = []
        for rect, a, b in self.lines:
            boxes = [
                (*r[:4], camera.register_ids[int(v)], r[5])
                for r, v in zip(self.cuts[a:b], ids[a:b], strict=True)
            ]
            packed.append((rect, boxes))
        reading = pc.merge(
            image, self.ink, (row for _, row in packed), camera.register, camera.keys
        )
        return pc.lc.Block(reading, None, tuple(packed))


class Camera:
    # Use the original single-pass line batching with our own analyze hook.
    _detect = First._detect

    def __init__(self, camera, reader, glass, step, mode="look"):
        if (
            camera.device != "cpu"
            or len(camera.register_ids) != EXT + N
            or camera.register_ids[EXT:].count(-1) != 1
        ):
            raise ValueError("Expected a CPU line camera")
        self.hole = camera.register_ids.index(-1, EXT)
        self.camera = camera
        self.register = camera.register
        if step not in STEPS or mode not in MODES or reader.hole != self.hole - EXT:
            raise ValueError("Incompatible line reader")
        self.strong = reader
        self.glass = glass
        self.step = int(step)
        self.mode = mode

    def analyze(self, path, axes, modes, stats):
        labels, fields = segments(path, axes)
        valid = (labels >= EXT) & (labels != self.hole)
        base = labels.copy()
        seats = {}
        for start in range(0, len(labels), side.T):
            block = slice(start, start + side.T)
            local = np.flatnonzero(valid[block])
            if not len(local):
                continue
            indices = start + local
            words = np.where(valid[block], labels[block] - EXT, self.hole - EXT)
            logits = self.strong(torch.from_numpy(words)[None])[0].numpy()[local]
            selection = layer(
                words[local], [x[indices] for x in fields], logits, self.hole - EXT
            )
            for i, seat in zip(indices, selection, strict=True):
                base[i] = seat.at + EXT
                stats["sites"] += 1
                if not self.glass.support[seat.at]:
                    stats["no_template"] += 1
                elif len(seat.near) == 1:
                    stats["certain"] += 1
                else:
                    seats[int(i)] = seat
        return base, seats

    @torch.inference_mode()
    def prepare(self, image, stats=None):
        if stats is None:
            stats = Counter()
        start = perf_counter()
        ink = pc.lc.prepare(image)
        rects = pc.lc.intervals(image)
        if len(rects) > pc.lc.MAX_ROWS:
            raise ValueError("Use fewer text lines")
        planes = []
        refs = []
        for rect in rects:
            x, y, r, b = rect
            plane, w = pc.alphabet.fit_ink(ink[y:b, x:r], limit=pc.alphabet.BOUND)
            refs.append((rect, w))
            planes.append(plane)
        paths = self._detect(planes, None, stats)
        cuts = []
        seats = {}
        layout = []
        codes = []
        for (rect, w), (path, (base, local)) in zip(refs, paths, strict=True):
            a = len(cuts)
            cuts.extend(pc.align(path, rect, w, ink, self.camera.register_ids))
            assert len(cuts) == a + len(base)
            if len(cuts) > pc.lc.LIMIT + 1:
                raise ValueError("Too many signs")
            seats.update({k + a: v for k, v in local.items()})
            layout.append((rect, a, len(cuts)))
            codes.extend(base)
        stats["first_s"] += perf_counter() - start
        ids = []
        images = []
        start = perf_counter()
        for i in seats:
            view = tile(image.crop(cuts[i][:4]))
            if view is None:
                stats["blank"] += 1
            else:
                images.append(view)
                ids.append(i)
        observations = dict(zip(ids, self.glass.costs(images), strict=True))
        stats["looks"] += len(ids)
        stats["moved"] += len(ids) if len(ids) > 1 else 0
        stats["second_s"] += perf_counter() - start
        stats["all"] += len(codes)
        return Field(
            ink, layout, np.asarray(codes, dtype=np.int32), cuts, seats, observations
        )

    def read(self, images):
        for image in images:
            try:
                field = self.prepare(image)
                yield field.pack(image, self.camera, field.read(self.step, self.mode))
            except ValueError as error:
                yield pc.lc.Block(None, str(error))
