"""Read a physical mark now, attach a removable text hypothesis later.

The encoder has no index of characters. Row numbers, rather than Unicode
values, travel in the visible layer. The matched crop always survives.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from hashlib import sha256
import math
import numpy as np
import torch
from torch.nn import functional as F

from .stream_folio import Folio
from .stream_typebank import Table, Matcher
from .stream_factor_code import Factors


def quantize(vectors):
    a = vectors.detach().float().cpu()
    if a.ndim != 2 or not min(a.shape) or not torch.isfinite(a).all():
        raise ValueError("expected finite directions")
    n = a.abs().amax(1, keepdim=True)
    if (n <= 0).any():
        raise ValueError("missing direction")
    return torch.round(a / n * 127).to(torch.int8)


def reconstruct(code):
    if (
        code.dtype != torch.int8
        or code.ndim != 2
        or (code == -128).any()
        or not (code.abs().amax(1) == 127).all()
    ):
        raise ValueError("expected signed directions")
    return F.normalize(code.float(), dim=1)


@dataclass(frozen=True)
class Decision:
    rows: tuple[int, ...]
    cosines: tuple[float, ...]
    leads: tuple[float, ...]
    accepted: tuple[bool, ...]
    packet: bytes
    bank: str

    def evidence(self):
        return tuple(c + 2 * d for c, d in zip(self.cosines, self.leads, strict=True))

    def digest(self):
        return sha256(self.packet).hexdigest()


@dataclass(frozen=True)
class TwoBlocks:
    """First two scores in each block. A common offset cannot reorder a block."""

    winners: np.ndarray
    first: np.ndarray
    second: np.ndarray
    count: int
    boundary: int
    bank: str

    def decide(self, shift=0.0, cut=(None, None)):
        """Use double precision for displacement so a winning raw cosine stays identifiable."""
        if (
            len(cut) != 2
            or not math.isfinite(shift)
            or abs(shift) > 1
            or any(t is not None and not math.isfinite(t) for t in cut)
        ):
            raise ValueError("expected two finite thresholds or None")
        if self.count == self.boundary and shift:
            raise ValueError("nothing to displace")
        n = len(self.winners)
        idx = np.arange(n)
        top = self.first.astype(np.float64)
        top[:, 1] += shift
        new = (top[:, 1] > top[:, 0]).astype(np.int64)
        val = top[idx, new]
        runner = np.maximum(self.second[idx, new].astype(np.float64) + new * shift, top[idx, 1 - new])
        diff = val - runner
        raw = self.first[idx, new].astype(np.float64)
        if not (np.isfinite(val).all() and np.isfinite(diff).all() and (diff >= 0).all()):
            raise ArithmeticError("invalid rank")
        limit = np.array([np.inf if t is None else t for t in cut], np.float64)
        keep = (raw + 2 * diff) >= limit[new]
        rows = tuple(self.winners[idx, new].tolist())
        rem, wire = Factors(self.count).pass_through(rows)
        if rem != rows:
            raise ArithmeticError("changed anonymous row")
        return Decision(
            rem, tuple(raw.tolist()), tuple(diff.tolist()), tuple(keep.tolist()), wire, self.bank
        )


class Index:
    def __init__(self, vectors, boundary):
        self.bank = Table(vectors)
        self.n = self.bank.channel.legal
        if not isinstance(boundary, int) or not 2 <= boundary <= self.n:
            raise ValueError("need two or more prior rows")
        self.boundary = boundary

    @torch.inference_mode()
    def ranks(self, features):
        key = self.bank._keys
        if (
            features.ndim != 2
            or features.shape[1] != key.shape[1]
            or len(features) > 131072
            or not torch.isfinite(features).all()
        ):
            raise ValueError("unexpected optical observations")
        limit = max(1, min(512, 2**22 // self.n))
        w = np.zeros((len(features), 2), np.int64)
        first = np.full(w.shape, -np.inf, np.float32)
        second = first.copy()
        for at in range(0, len(features), limit):
            sl = slice(at, at + limit)
            p = features[sl].detach().cpu().float() @ key.T
            for i, (start, end) in enumerate(((0, self.boundary), (self.boundary, self.n))):
                if start == end:
                    continue
                part = p[:, start:end]
                top, r = part.max(1)
                w[sl, i] = r.numpy() + start
                first[sl, i] = top.numpy()
                part.scatter_(1, r[:, None], -torch.inf)
                second[sl, i] = part.max(1).values.numpy()
        return TwoBlocks(w, first, second, self.n, self.boundary, self.bank.sha)

    def read_addresses(self, d):
        if d.bank != self.bank.sha:
            raise ValueError("wrong bank")
        rec = self.bank.channel.recover(d.packet)
        if d.rows != rec.ids or any(a or b for a, b in rec.errors):
            raise ValueError("wrong or damaged packet")
        return rec.ids


class Reader:
    def __init__(self, matcher: Matcher, index: Index, displacement: float, cutoffs):
        self.matcher = matcher
        self.index = index
        self.displacement = displacement
        self.cutoffs = tuple(cutoffs)

    @torch.inference_mode()
    def predict(self, marks: Folio):
        views = (
            self.matcher.views(marks)["central"]
            if len(marks)
            else torch.empty((0, self.index.bank._keys.shape[1]))
        )
        return self.index.ranks(views).decide(self.displacement, self.cutoffs)

    def attach(self, marks: Folio, decision: Decision, book: str, *, hide_uncertain=True):
        if len(book) != self.index.n or len(book) != len(set(book)):
            raise ValueError("misaligned address book")
        rows = self.index.read_addresses(decision)
        cells = tuple(
            replace(
                g,
                text=None,
                suggested=book[j] if keep or not hide_uncertain else None,
                confidence=None,
                method="reading hypothesis",
            )
            for g, j, keep in zip(marks.cells, rows, decision.accepted, strict=True)
        )
        out = Folio(cells)
        if out.fingerprint != marks.fingerprint:
            raise RuntimeError("altered original")
        return out
