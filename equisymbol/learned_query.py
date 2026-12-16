"""Teach a frozen visual reader to ask a new question with one vector.

An input document becomes the evidence field of the normal interval reader.
The 128 numbers occupy its one question slot. Outputs are slices of the
original request. There is no token vocabulary or character decoding here.
"""

from __future__ import annotations
from dataclasses import dataclass
from pathlib import Path
from hashlib import sha256

import numpy as np
import torch
from safetensors.torch import load

from radial.stream_folio import Folio
from radial.stream_image_pointer import INTERVAL
from radial.stream_spot import Span
from .context_reader import Reader, optical
from .visual_moments import logits
from .visual_runs import CHANNELS

D = 128
LIMIT = 256


def width(n):
    if not 1 <= n <= LIMIT:
        raise ValueError("Use one to 256 visible input cells")
    return 32 * ((n + 32) // 32)


def geometry(n):
    """The original reader's two positional fields with all cross-matches zero."""
    z = np.zeros((width(n), CHANNELS), dtype=np.float32)
    for i, m in ((0, 1), (1, n)):
        target = z[i : i + m]
        j = np.arange(m, dtype=np.float64)
        target[:, 0] = i == 0
        target[0, 1] = target[-1, 2] = 1
        target[:, 3] = np.rint(255 * j / max(1, m - 1)) / 255
        target[:, 4] = np.rint(255 / np.sqrt(j + 1)) / 255
        target[:, 5] = np.rint(255 / np.sqrt(m - j)) / 255
        target[:, 6] = np.rint(255 * m / 1024) / 255
        target[:, 7] = j % 192 == 0
    return z


def index(start, end):
    """Inclusive zero-based endpoints on the anonymous document."""
    return (start + 1) * INTERVAL + end - start


def addresses(scores):
    """Earliest optimum on ties. Right endpoint is exclusive in this API."""
    ids = scores.argmax(-1)
    left = ids // INTERVAL - 1
    return left, left + 1 + ids % INTERVAL


def score(layer, prompt, strip, features, sizes):
    if prompt.shape != (D,) or strip.ndim != 3 or strip.size(2) != D:
        raise ValueError("Invalid visual query")
    b = strip.size(0)
    if sizes.shape != (b,):
        raise ValueError("One length per document")
    projected = torch.cat([prompt.view(1, 1, D).expand(b, 1, D), strip], 1)
    fields = torch.stack((torch.ones_like(sizes), sizes), -1)
    return logits(layer, projected, features, fields).float()


@dataclass(frozen=True)
class Query:
    """A single learned assignment on the existing reader with one exact lookup."""

    reader: Reader
    vector: torch.Tensor

    def __post_init__(self):
        if (
            self.vector.shape != (D,)
            or self.vector.dtype != torch.float32
            or not torch.isfinite(self.vector).all()
            or self.vector.requires_grad
            or self.vector.device != self.reader.device
            or self.reader.layer.training
        ):
            raise ValueError("Require one frozen FP32 vector and a matching reader")

    @classmethod
    def load(cls, reader, file, digest):
        blob = Path(file).read_bytes()
        if not digest or sha256(blob).hexdigest() != digest:
            raise ValueError("Changed query file")
        state = load(blob)
        if (
            set(state) != {"prompt", "reader"}
            or state["reader"].dtype != torch.uint8
            or state["reader"].shape != (32,)
            or bytes(state["reader"].tolist()).hex() != reader.fit
        ):
            raise ValueError("Require the reader used to learn this query")
        return cls(reader, state["prompt"].to(reader.device))

    @torch.inference_mode()
    def select(self, question: Folio):
        """Return an actual, unlabelled interval. Do not decode a name to find it."""
        if not isinstance(question, Folio):
            raise TypeError("Pass a visual folio")
        n = len(question)
        size = width(n)
        page = question.strip_labels()
        device = self.reader.device
        layer = self.reader.layer
        x = optical(self.reader.eye, page.cells).to(device)
        cells = layer.encoder.optical(x)
        strip = cells.new_zeros(1, size - 1, D)
        strip[0, :n] = cells
        meta = torch.from_numpy(geometry(n)).unsqueeze(0).to(device)
        lengths = torch.tensor([n], device=device)
        scores = score(layer, self.vector, strip, meta, lengths)
        a, b = addresses(scores)
        p1, p2 = scores.softmax(-1).topk(2).values[0].tolist()
        lo, hi = int(a.item()), int(b.item())
        if not (0 <= lo < hi <= n and 0 <= p2 <= p1 <= 1):
            raise ArithmeticError("Invalid interval")
        return Span("question", lo, hi, page.take(range(lo, hi)), p1, p2)

    def visit(self, question: Folio, collection):
        """Send only the selected picture to an in-memory or caller-owned index."""
        from radial.ilm.library import Library

        if not isinstance(question, Folio):
            raise TypeError("Use the visual model to prepare a document")
        return Library(self, collection, model=self.reader).visit(question)
