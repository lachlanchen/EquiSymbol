"""A reading before tokenization with no character gallery.

Three independent digits cover the Unicode scalar space exactly. The carrier
of an unknown mark remains its original pixels. A scalar is only a hypothesis.
"""

from __future__ import annotations
from dataclasses import dataclass
from types import SimpleNamespace

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from .stream_reading_layer import Layer, FEATURES, HIDDEN, LENGTH
from .stream_optical_words import OpticalReader
from .stream_folio import Folio

RADIX = (181, 96, 64)
SIZE = 1112064
GAP = 2048
START = 0xD800
END = 0xE000


def split(u):
    if not isinstance(u, int) or isinstance(u, bool) or u < 0 or START <= u < END or u > 0x10FFFF:
        raise ValueError("Require a Unicode scalar")
    x = u - (GAP if u >= END else 0)
    head, d2 = divmod(x, RADIX[2])
    d0, d1 = divmod(head, RADIX[1])
    return d0, d1, d2


def join(digits):
    if len(digits) != 3 or any(
        not isinstance(i, int) or isinstance(i, bool) or i < 0 or i >= n for i, n in zip(digits, RADIX)
    ):
        raise ValueError("Illegal scalar digit")
    a, b, c = digits
    x = (a * RADIX[1] + b) * RADIX[2] + c
    return x + (GAP if x >= START else 0)


def letters(keys):
    return "".join(chr(join(v)) for v in keys)


class ScalarLayer(nn.Module):
    def __init__(self):
        super().__init__()
        self.context = Layer(1, "field")
        del self.context.head
        self.adapter = nn.Sequential(
            nn.Linear(FEATURES + HIDDEN, 768), nn.GELU(), nn.Linear(768, HIDDEN)
        )
        self.norm = nn.LayerNorm(HIDDEN)
        self.out = nn.Linear(HIDDEN, sum(RADIX))

    def forward(self, x, valid=None):
        h = self.context.contextual(x, valid)
        combined = torch.cat((x, h), -1)
        return self.out(self.norm(h + self.adapter(combined)))

    def sizes(self):
        def size(m):
            return sum(v.numel() for v in m.parameters())

        return dict(
            context=size(self.context),
            adapter=size(self.adapter) + size(self.norm),
            readout=size(self.out),
            total=size(self),
            camera=908352,
        )


def modes(logits):
    if logits.size(-1) != sum(RADIX):
        raise ValueError("Three categorical laws required")
    parts = logits.float().split(RADIX, -1)
    out = [p.log_softmax(-1).max(-1) for p in parts]
    return torch.stack([v.indices for v in out], -1), sum(v.values for v in out)


@dataclass(frozen=True)
class Reading:
    original: Folio
    digits: tuple[tuple[int, int, int], ...]
    logp: tuple[float, ...]

    @property
    def text(self):
        return letters(self.digits)


class ScalarLens:
    def __init__(self, eye, net):
        if eye.training or net.training:
            raise ValueError("Use frozen inference weights")
        self.eye = eye
        self.net = net
        self.device = next(net.parameters()).device

    @torch.inference_mode()
    def read(self, pictures):
        fields = list(pictures)
        if not fields:
            return []
        if any(not isinstance(f, Folio) or not len(f) for f in fields):
            raise ValueError("Use nonempty fields of ordered pictures")
        values = OpticalReader.observe(
            SimpleNamespace(camera=self.eye), [f.strip_labels() for f in fields]
        )
        batches = [
            (j, v[k : k + LENGTH]) for j, v in enumerate(values) for k in range(0, len(v), LENGTH)
        ]
        rows = [[] for _ in fields]
        probs = [[] for _ in fields]
        for i in range(0, len(batches), 16):
            part = batches[i : i + 16]
            x = pad_sequence([v for _, v in part], batch_first=True).to(self.device)
            keep = (
                torch.arange(x.shape[1], device=self.device)
                < torch.tensor([len(v) for _, v in part], device=self.device)[:, None]
            )
            digits, prob = modes(self.net(x, keep))
            if not torch.isfinite(prob).all():
                raise ArithmeticError("Invalid probability")
            for (j, v), d, p in zip(part, digits.tolist(), prob.tolist(), strict=True):
                rows[j].extend(tuple(s) for s in d[: len(v)])
                probs[j].extend(p[: len(v)])
        return [Reading(f, tuple(r), tuple(p)) for f, r, p in zip(fields, rows, probs, strict=True)]
