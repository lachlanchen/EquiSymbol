"""A learned first action on the ink of a question.

The address predictor is shared with the visual library. Sentences are
never parsed as commands. An exact zero leaves the page unopened.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import math
from pathlib import Path

import numpy as np
import torch

from radial.ilm.language import Copy
from radial.ilm.library import Reference
from radial.stream_deictic import DIM, KEY, LIMIT, WIDTH, Pointer, picture
from radial.stream_folio import Folio
from radial.stream_scroll import Address
from .library import HERE, POINTER

FEATURES = ("length", "bag", "context")
DIMENSIONS = (1, 4 * DIM, 6 * DIM)


def load_reader(device="cpu"):
    return Pointer.load(HERE / "subject.safetensors", POINTER, device=device)


def pixels(questions, device="cpu", cell=picture):
    """A batch of unlabelled drawings with optional per-call pixel caching."""
    sizes = [len(q) for q in questions]
    if (
        not sizes
        or min(sizes) < 1
        or max(sizes) > LIMIT
        or any(not isinstance(q, Folio) for q in questions)
    ):
        raise ValueError(f"Use a nonempty batch of questions with one to {LIMIT} glyphs")
    raw = np.zeros((len(sizes), max(sizes), 512), dtype=np.float32)
    for j, q in enumerate(questions):
        raw[j, : sizes[j]] = np.stack([cell(g) for g in q.cells])
    return torch.from_numpy(raw).to(device), torch.tensor(sizes, device=device)


@dataclass(frozen=True)
class Seen:
    original: torch.Tensor
    hidden: torch.Tensor
    valid: torch.Tensor
    lengths: torch.Tensor

    def summaries(self, *, controls=False):
        """Reduce over existing cells. Mask before each non-linear reduction."""

        def reduce(value):
            x = value.to(torch.float64)
            include = self.valid[:, :, None]
            n = self.lengths[:, None].double()
            mean = x.masked_fill(~include, 0).sum(1) / n
            variance = (x - mean[:, None]).square().masked_fill(~include, 0).sum(1) / n
            return (
                mean,
                variance.sqrt(),
                x.masked_fill(~include, -torch.inf).amax(1),
                x.masked_fill(~include, torch.inf).amin(1),
            )

        leading = self.hidden[:, 0].double()
        last = self.hidden[torch.arange(len(leading), device=leading.device), self.lengths - 1].double()
        context = torch.cat((*reduce(self.hidden), leading, last), dim=1)
        if not controls:
            return context
        return self.lengths.double()[:, None], torch.cat(reduce(self.original), dim=1), context


def observe(reader, shape, total):
    """Run the original question-only trunk once, without installing forward hooks."""
    net = reader.net
    n = shape.shape[1]
    pos = torch.arange(n, device=shape.device)
    active = pos[None] < total[:, None]
    start = pos[None] - torch.where(active, 0, total[:, None])
    end = total[:, None] - pos[None] - 1
    side = torch.stack([active, ~active, start == 0, end == 0, start / 64, end / 64], -1).float()
    original = net.image(shape[:, :, :256]) + net.stable(shape[:, :, 256:])
    x = original + net.region(side)
    for layer in net.layers:
        x = layer(x, active, net.cos[:n], net.sin[:n])
    return Seen(original, x, active, total)


def table(reader, seen):
    """Complete exactly the pointer scores for those questions that need a page."""
    net = reader.net
    x = seen.hidden
    pos = torch.arange(x.shape[1], device=x.device)
    left, right, a, b = net.head(x).split([KEY, KEY, 1, 1], -1)
    value = torch.bmm(left, right.transpose(1, 2)).float() / math.sqrt(KEY)
    gap = pos[None, :] - pos[:, None]
    score = value + a.float() + b.transpose(1, 2).float() + net.length[gap.clamp(0, WIDTH - 1)]
    return score.masked_fill(~((gap >= 0) & (gap < WIDTH) & seen.valid[:, None, :]), -torch.inf)


def reference(question, scores):
    """Return physical addresses only. The collection never receives a script label."""
    n = len(question)
    scores = scores[:n, :n].reshape(-1)
    p = scores.softmax(0)
    if not torch.isfinite(p).all():
        raise ValueError("Nonfinite visual reference")
    i, j = divmod(int(scores.argmax()), n)
    mass = p.topk(min(2, p.numel())).values.tolist()
    address = Address(i, j + 1 - i)
    copy = Copy(question.fingerprint, address.pack(), address.cells(question).fingerprint)
    return Reference(question, copy, mass[0], mass[1] if len(mass) > 1 else 0.0)


@dataclass(frozen=True)
class Choice:
    score: float | None
    request: Reference | None

    def __post_init__(self):
        if self.score is not None and not math.isfinite(self.score):
            raise ValueError("Nonfinite decision score")
        if (self.score is not None and self.score > 0) != (self.request is not None):
            raise ValueError("Score and request disagree")

    def record(self):
        return dict(
            score=self.score,
            reason="overlength"
            if self.score is None
            else ("direct" if self.request is None else "look_up"),
            request=None if self.request is None else self.request.record(),
        )


class Gate:
    """A first action whose input is the shared visual representation."""

    def __init__(self, reader, weights):
        w = np.array(weights, dtype=np.float64, copy=True)
        if w.shape != (DIMENSIONS[-1] + 1,) or not np.isfinite(w).all():
            raise ValueError("Expected one contextual row and its intercept")
        self.reader = reader
        self.weights = torch.from_numpy(w).to(reader.device)

    @classmethod
    def load(cls, file, pin, *, device="cpu", reader=None):
        data = Path(file).read_bytes()
        if sha256(data).hexdigest() != pin:
            raise ValueError("Unexpected decision parameters")
        return cls(
            reader if reader is not None else load_reader(device), np.frombuffer(data, dtype="<f8")
        )

    @torch.inference_mode()
    def decide(self, question):
        if not isinstance(question, Folio) or not len(question):
            raise ValueError("Provide a nonempty folio")
        if len(question) > LIMIT:
            return Choice(None, None)
        q = question.strip_labels()
        state = observe(self.reader, *pixels([q], self.reader.device))
        value = float((state.summaries()[0] * self.weights[:-1]).sum() + self.weights[-1])
        if not math.isfinite(value):
            raise ValueError("Nonfinite question state")
        return Choice(value, reference(q, table(self.reader, state)[0]) if value > 0 else None)
