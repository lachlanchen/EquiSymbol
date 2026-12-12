"""A visual alphabet whose entries can be added without an embedding update.

The caller owns the originals. Indexes travel through a balanced product code.
A name or a replacement glyph is a second, optional projection of the index.
A cosine score is never a calibrated probability.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load

from .stream_atlas import StrokeEncoder, luminance
from .stream_factor_code import Factors
from .stream_folio import Folio


VIEWS = ("cell", "central", "joint")
WIDTH = 128


class Encoder(StrokeEncoder):
    def __init__(self):
        super().__init__("standard")
        self.output = WIDTH
        self.projection = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 9, WIDTH, bias=False), nn.BatchNorm1d(WIDTH)
        )


def rectangle(ink, central):
    """Normalize the visual view, never the original. Values in [0,1] are ink."""
    if ink.ndim != 2 or not ink.size:
        raise ValueError("missing ink plane")
    if central:
        # Ignore weak scan ghosts. Only this branch suppresses thin border rulings.
        h, w = ink.shape
        hard = (ink > 0.27).astype(np.uint8)
        n, cc, boxes, _ = cv2.connectedComponentsWithStats(hard, 8)
        include = np.zeros(n, np.uint8)
        for i, (x, y, u, v, a) in enumerate(boxes[1:], 1):
            if (v > 0.62 * h and u < 0.14 * w and (x + u <= 0.18 * w or x > 0.82 * w)) or (
                u > 0.62 * w and v < 0.14 * h and (y + v <= 0.18 * h or y > 0.82 * h)
            ):
                continue
            if a >= max(2, 0.0008 * w * h):
                include[i] = 1
        x, y, u, v = cv2.boundingRect(include[cc])
        if u > 0.16 * w and v > 0.16 * h:
            ink = ink[y : y + v, x : x + u]
    h, w = ink.shape
    a, b = max(1, round(40 * w / max(w, h))), max(1, round(40 * h / max(w, h)))
    x, y = (48 - a) // 2, (48 - b) // 2
    canvas = np.zeros((48, 48), np.uint8)
    patch = cv2.resize(ink, (a, b), interpolation=cv2.INTER_AREA if max(w, h) > 40 else cv2.INTER_LINEAR)
    canvas[y : y + b, x : x + a] = np.rint(np.clip(patch, 0.0, 1.0) * 255).astype(np.uint8)
    return canvas


def pair(g):
    """Produce two intensity-only views of an anonymous RGBA cell."""
    gray = luminance(g)
    margin = np.concatenate((gray[0], gray[-1], gray[:, 0], gray[:, -1]))
    sign = 1 if np.median(margin) > 127 else -1
    ink = sign * (float(np.percentile(gray, 96 if sign > 0 else 4)) - gray.astype("f"))
    ink = np.clip(ink / max(float(np.percentile(ink, 99)), 40.0), 0.0, 1.0)
    return rectangle(ink, False), rectangle(ink, True)


@torch.inference_mode()
def embed(net, imgs, cap=256):
    """Local features in evaluation mode. Optional None gives raw normalized pixels."""
    if not len(imgs) or imgs.dtype != np.uint8 or imgs.shape[1:] != (48, 48):
        raise ValueError("a stack of physical views is required")
    if net is not None and net.training:
        raise RuntimeError("example queries may not change running statistics")
    device = "cpu" if net is None else next(net.parameters()).device
    values = []
    for i in range(0, len(imgs), cap):
        x = torch.as_tensor(imgs[i : i + cap], device=device, dtype=torch.float32).div_(255)
        v = F.normalize(x.flatten(1), dim=1) if net is None else net(x[:, None])
        values.append(v.cpu())
    result = torch.cat(values)
    if not torch.isfinite(result).all():
        raise ArithmeticError("nonfinite support")
    return result


@torch.inference_mode()
def compile_bank(net, imgs, idx, size, chunk=1024):
    """One vote per example, including multiple views of one entry."""
    idx = torch.as_tensor(idx, dtype=torch.int64)
    if idx.shape != (len(imgs),) or size <= 0 or size > 2**20 or idx.min() < 0 or idx.max() >= size:
        raise ValueError("unassigned sample")
    total = torch.zeros((size, 2304 if net is None else net.output))
    for start in range(0, len(imgs), chunk):
        rows = slice(start, start + chunk)
        total.index_add_(0, idx[rows], embed(net, imgs[rows]))
    if (total.norm(dim=1) < 1e-6).any():
        raise ValueError("entry with no visual evidence")
    return F.normalize(total, dim=1)


@dataclass(frozen=True)
class Decisions:
    addresses: tuple[int, ...]
    scores: tuple[float, ...]
    leads: tuple[float, ...]
    packet: bytes
    bank: str


def fingerprint(x):
    return sha256(np.asarray(x.detach().cpu().contiguous(), dtype="<f4").tobytes()).hexdigest()


class Table:
    """Read without Unicode. The certificate binds a row order and the score matrix."""

    def __init__(self, keys):
        keys = keys.detach().cpu().float().contiguous().clone()
        if (
            keys.ndim != 2
            or not 1 <= keys.shape[0] <= 2**20
            or not keys.shape[1]
            or not torch.allclose(keys.norm(dim=1), torch.ones(len(keys)), rtol=2e-5, atol=2e-6)
        ):
            raise ValueError("unit rows required")
        self._keys = keys
        self.sha = fingerprint(keys)
        self.channel = Factors(len(keys))

    def gather(self, indices):
        return self._keys[list(indices)].clone()

    def recover(self, choice):
        if choice.bank != self.sha:
            raise ValueError("This decision was made for a different alphabet")
        return self.channel.recover(choice.packet).ids

    @torch.inference_mode()
    def predict(self, points):
        if (
            points.ndim != 2
            or points.shape[1] != self._keys.shape[1]
            or len(points) > 131072
            or not torch.isfinite(points).all()
        ):
            raise ValueError("misaligned query")
        ids = []
        scores = []
        gaps = []
        for x in points.split(max(1, min(512, 2**22 // len(self._keys)))):
            p = x.detach().float().cpu() @ self._keys.T
            best, i = p.max(dim=1)
            ids.extend(i.tolist())
            scores.extend(best.tolist())
            p.scatter_(1, i[:, None], -2.0)
            gaps.extend((best - p.max(dim=1).values).tolist())
        restored, raw = self.channel.pass_through(ids)
        if tuple(ids) != restored:
            raise ArithmeticError("decision failed to cross the output code")
        return Decisions(restored, tuple(scores), tuple(gaps), raw, self.sha)


@dataclass(frozen=True)
class Match:
    query: Folio
    selected: Folio
    decision: Decisions


class Matcher:
    def __init__(self, net):
        self.net = net.eval()

    @classmethod
    def restore(cls, source, expected):
        data = Path(source).read_bytes()
        if sha256(data).hexdigest() != expected:
            raise ValueError("unrecognized visual encoder")
        net = Encoder()
        net.load_state_dict(load(data), strict=True)
        return cls(net)

    def views(self, query: Folio):
        if not len(query):
            return {k: torch.empty(0, WIDTH) for k in VIEWS}
        z = np.stack([pair(cell) for cell in query.cells])
        a, b = embed(self.net, z.reshape(-1, 48, 48)).view(len(query), 2, WIDTH).unbind(1)
        return dict(cell=a, central=b, joint=F.normalize(a + b, dim=1))

    def reference(self, examples, query, mode="joint", values=None):
        """Each Folio in examples is one class. Multiple samples improve its estimate.
        A missing output alphabet returns the first original picture in each family.
        """
        examples = tuple(examples)
        if not examples or any(not len(x) for x in examples) or mode not in VIEWS:
            raise ValueError("a nonempty set of examples is required")
        if values is None:
            values = Folio(tuple(g.cells[0].anonymous() for g in examples))
        if len(values) != len(examples):
            raise ValueError("missing output symbol")
        all_cells = Folio(tuple(g for e in examples for g in e.cells))
        idx = torch.arange(len(examples)).repeat_interleave(torch.tensor([len(x) for x in examples]))
        rows = torch.zeros(len(examples), WIDTH)
        rows.index_add_(0, idx, self.views(all_cells)[mode])
        table = Table(F.normalize(rows, dim=1))
        decisions = table.predict(self.views(query)[mode])
        return Match(query, values.take(table.recover(decisions)), decisions)
