"""Visual retrieval from anonymous example sets and an optional coded name table.

The selected drawing is a pointer into the caller's originals. Recognition
can fail or be disabled while an observation remains a first-class glyph.
"""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import math
import cv2
import numpy as np
import torch
from safetensors.torch import load_file
from .stream_open_sign import Eye, DIM, SCALE
from .glyph_sign import center, PRINT
from .stream_folio import Glyph, Folio
from .stream_example_bank import one

WIDTH = 4
GROUPS = DIM // WIDTH
SIZE = 256
PREFIX = SIZE * DIM * 4
READINGS = 12480


def balanced(codes):
    """One byte selects a row of a Walsh matrix concatenated with its negative."""
    y = np.asarray(codes)
    if y.dtype != np.uint8 or y.ndim != 1 or not 0 < len(y) <= 4096:
        raise ValueError("expected 1..4096 byte addresses")
    parity = np.array([1 - 2 * (i.bit_count() % 2) for i in range(SIZE)], np.int8)
    z = parity[np.bitwise_and(y[:, None], np.arange(SIZE, dtype=np.uint8))]
    return np.stack([z, -z], -1).reshape(len(y), SIZE * 2)


def address(signs):
    """Reject a word outside the certified radius rather than force an address."""
    y = np.asarray(signs)
    if y.ndim != 2 or y.shape[1] != 2 * SIZE or not 0 < len(y) <= 4096 or not np.isin(y, [-1, 1]).all():
        raise ValueError("expected pairs of signed directions")
    x = y[:, ::2].astype(np.int32) - y[:, 1::2].astype(np.int32)
    for k in range(8):
        n = 1 << k
        view = x.reshape(len(x), -1, 2, n)
        a, b = view[:, :, 0].copy(), view[:, :, 1].copy()
        view[:, :, 0] = a + b
        view[:, :, 1] = a - b
    best = x.argmax(1)
    distance = SIZE - x.max(1) // 2
    if np.any(2 * distance >= SIZE):
        raise ValueError("ambiguous or damaged code")
    return best.astype(np.uint8), distance


def unit(v):
    a = np.asarray(v, np.float64)
    if a.ndim != 2 or a.shape[1] != DIM or not len(a) or not np.isfinite(a).all():
        raise ValueError("incomplete direction")
    lengths = np.linalg.norm(a, axis=1, keepdims=True)
    if not np.isfinite(lengths).all() or np.any(lengths <= 0):
        raise ValueError("empty direction")
    return a / lengths


def ranking(values, k=5):
    """Log-mean-exp or cosine divided by the same temperature for all options."""
    x = np.asarray(values, dtype=np.float64)
    if x.ndim != 2 or not x.shape[0] or not x.shape[1] or not np.isfinite(x).all() or k < 1:
        raise ValueError("finite row scores needed")
    y = x.copy()
    ids = np.empty((len(y), min(k, y.shape[1])), np.int32)
    for j in range(ids.shape[1]):
        ids[:, j] = y.argmax(1)
        y[np.arange(len(x)), ids[:, j]] = -np.inf
    scores = np.take_along_axis(x, ids, axis=1)
    p = 1.0 / np.exp(SCALE * (x - scores[:, :1])).sum(axis=1)
    return ids, scores, p


class BlockHead:
    """A block dictionary with an exact Walsh byte representation for each selection.

    Neither dense output directions nor the codeword expansion need to be
    materialized during ordinary serving. The denominators are derived once.
    """

    def __init__(self, data):
        blob = bytes(data)
        if len(blob) <= PREFIX or (len(blob) - PREFIX) % GROUPS:
            raise ValueError("incomplete name table")
        self.centers = np.frombuffer(blob, "<f4", count=SIZE * DIM).reshape(GROUPS, SIZE, WIDTH)
        self.codes = np.frombuffer(blob, np.uint8, offset=PREFIX).reshape(-1, GROUPS)
        if not np.isfinite(self.centers).all():
            raise ValueError("invalid centroid")
        squares = (self.centers.astype(np.float64) ** 2).sum(-1)
        self.norm = np.sqrt(sum(squares[i, c] for i, c in enumerate(self.codes.T)))
        if np.any(self.norm <= 0):
            raise ValueError("undefined class direction")

    @classmethod
    def load(cls, path, pin):
        data = Path(path).read_bytes()
        if not pin or sha256(data).hexdigest() != pin:
            raise ValueError("unverified table")
        obj = cls(data)
        if len(obj.codes) != READINGS:
            raise ValueError("bad catalogue size")
        return obj

    def dense(self):
        """For verification only."""
        x = self.centers[np.arange(GROUPS), self.codes]
        return unit(x.reshape(len(x), DIM))

    def scores(self, queries):
        v = unit(queries).reshape(-1, GROUPS, WIDTH)
        out = np.zeros((len(v), len(self.codes)), np.float64)
        for i in range(GROUPS):
            dots = np.einsum("ik,jk->ij", v[:, i], self.centers[i], optimize=False)
            out += dots[:, self.codes[:, i]]
        return out / self.norm


class PictureIndex:
    """Order groups by enrollment, examples by arrival. One to five per group."""

    def __init__(self, directions, sizes):
        self.keys = unit(directions)
        w = np.asarray(sizes)
        if (
            w.ndim != 1
            or w.dtype.kind not in "iu"
            or not len(w)
            or w.min() < 1
            or w.max() > 5
            or int(w.sum()) != len(self.keys)
        ):
            raise ValueError("expected one to five examples per slot")
        self.sizes = w.astype(np.int64)
        self.starts = np.cumsum(np.r_[0, self.sizes[:-1]])

    def search(self, query):
        # A BLAS remainder kernel can change the last bit for equal rows.
        # Contract every dot in the same order even for a partial final block.
        sim = np.einsum("ik,jk->ij", unit(query), self.keys, optimize=False)
        hi = np.maximum.reduceat(sim, self.starts, axis=1)
        # Cosine times 36 is in [-36,36]. Shift by group maximum for normalization.
        residual = np.exp(SCALE * (sim - np.repeat(hi, self.sizes, axis=1)))
        scores = hi + np.log(np.add.reduceat(residual, self.starts, axis=1) / self.sizes) / SCALE
        ids, ordered, p = ranking(scores)
        start = self.starts[ids[:, 0]]
        offsets = np.arange(self.sizes.max())[None, :]
        ix = start[:, None] + offsets
        choices = np.take_along_axis(sim, ix.clip(max=len(self.keys) - 1), axis=1)
        choices[offsets >= self.sizes[ids[:, 0], None]] = -np.inf
        original = start + choices.argmax(1)
        return ids, ordered, p, original


def raster(cell: Glyph):
    """Use only visible pixels; the uncomposited input is retained separately."""
    rgba = cell.pixels()
    gray = cv2.cvtColor(rgba, cv2.COLOR_RGBA2GRAY)
    darkness = (((255 - gray).astype(np.uint16) * rgba[:, :, 3] + 127) // 255).astype(np.uint8)
    edges = np.r_[darkness[0], darkness[-1], darkness[1:-1, 0], darkness[1:-1, -1]]
    ink = 255 - darkness if np.median(edges) > 127 else darkness
    item = center(ink.astype(np.float32) / 255.0)
    if item is None or not np.ptp(darkness):
        raise ValueError("no contrast")
    return item[0]


def load_eye(path, pin, device="cpu"):
    if not pin or sha256(Path(path).read_bytes()).hexdigest() != pin:
        raise ValueError("unverified eye")
    model = Eye().eval().requires_grad_(False)
    model.load_state_dict(load_file(str(path), device="cpu"), strict=True)
    return model.to(device)


@dataclass(frozen=True)
class Decision:
    source: Glyph
    similarity: float
    confidence: float
    slot: int
    ordinal: int
    example: Glyph | None
    accepted: bool

    @property
    def answer(self):
        return Folio((self.example if self.accepted and self.example is not None else self.source,))

    @property
    def pair(self):
        return Folio((self.source, self.example)) if self.example is not None else self.answer


class Gallery:
    """Keep the exact caller's pictures visible, including when automatic use is declined."""

    def __init__(self, eye, groups, threshold=None):
        self.eye = eye
        self.threshold = threshold
        if threshold is not None and (not math.isfinite(threshold) or not 0 <= threshold <= 1):
            raise ValueError("invalid threshold")
        groups = [tuple(one(x) for x in group) for group in groups]
        if not groups or min(map(len, groups)) < 1 or max(map(len, groups)) > 5:
            raise ValueError("expected ordered sets with up to five members")
        self.items = tuple(x for g in groups for x in g)
        z = []
        for j in range(0, len(self.items), 256):
            tiles = np.stack([raster(x) for x in self.items[j : j + 256]])
            z.append(eye.see(tiles)[0].cpu().numpy())
        self.index = PictureIndex(np.vstack(z), [len(g) for g in groups])

    @torch.inference_mode()
    def read(self, value, *, joint=None):
        src = one(value, joint)
        try:
            tile = raster(src)
        except ValueError:
            return Decision(src, 0.0, 0.0, -1, -1, None, False)
        v, k = self.eye.see(tile)
        ids, s, p, ref = self.index.search(v.cpu().numpy())
        score = float(p[0]) * float(k.double().softmax(-1)[0, :PRINT].sum().clamp(0, 1))
        return Decision(
            src,
            float(s[0, 0]),
            score,
            int(ids[0, 0]),
            int(ref[0]),
            self.items[int(ref[0])],
            self.threshold is not None and score >= self.threshold,
        )
