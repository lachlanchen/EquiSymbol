"""Train visual relations on full pages with paired, absent or partial labels.

A page is stored once. The caller can keep many questions about it and choose
a subset for each update. No glyph names, truth boxes or source text enter the
neural module. Supports any page stream carrying line breaks.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple
import numpy as np
import torch
from . import ink, point, relation
from .point_learning import rate
from .language import Tape, Input
from .regions import Grid, Projection
from ..stream_scroll import Address


@dataclass(frozen=True)
class Example:
    request: object
    first: object = None
    second: object = None


@dataclass(frozen=True)
class Region:
    """A rectangle in image coordinates, only for supervision."""

    rectangle: tuple[float, float, float, float]


class Lesson(NamedTuple):
    page: point.Field
    queries: point.Request
    labels: torch.Tensor

    def take(self, indices):
        if not isinstance(indices, torch.Tensor):
            indices = torch.as_tensor(indices, device=self.labels.device, dtype=torch.long)
        x, k = self.queries
        return Lesson(
            self.page,
            point.Request(x.index_select(1, indices), k.index_select(1, indices)),
            self.labels.index_select(1, indices),
        )


@dataclass(frozen=True)
class Prepared:
    page: np.ndarray
    lines: np.ndarray
    prompts: np.ndarray
    sizes: np.ndarray
    labels: np.ndarray

    def check(self):
        n = len(self.page)
        count = len(self.prompts)
        k = self.prompts.shape[1] if self.prompts.ndim == 3 else 0
        if (
            not 1 <= n <= 262144
            or self.page.shape != (n, ink.SIZE)
            or self.lines.shape != (n,)
            or self.lines.dtype.kind not in "iu"
            or self.page.dtype != np.uint8
            or min(self.lines) < 0
            or (self.lines[1:] < self.lines[:-1]).any()
        ):
            raise ValueError("Invalid visual field or nonmonotone row numbers")
        if (
            not 1 <= count
            or not 1 <= k <= relation.MAX_QUERY
            or self.sizes.shape != (count,)
            or self.sizes.dtype.kind not in "iu"
            or self.prompts.dtype != np.uint8
            or self.prompts.shape != (count, k, ink.SIZE)
            or not 1 <= min(self.sizes) <= max(self.sizes) <= k
        ):
            raise ValueError("Invalid prompts")
        if self.labels.shape != (count, 2) or self.labels.dtype.kind != "i" or self.labels.min() < -2:
            raise ValueError("Use one pair of signed integer addresses per question")
        positive = self.labels[self.labels >= 0]
        at, width = np.divmod(positive, ink.MAX_SPAN)
        if (
            (at >= n).any()
            or (at + width >= n).any()
            or (self.lines[at] != self.lines[at + width]).any()
        ):
            raise ValueError("A visual interval must be contained in one row")

    def load(self, device="cpu"):
        self.check()

        def t(x):
            return torch.as_tensor(x, device=device)[None]

        return Lesson(
            point.Field(t(self.page), t(self.lines)),
            point.Request(t(self.prompts), t(self.sizes)),
            t(self.labels).long(),
        )


def boxes(tape):
    parts = tape.doc.index
    if len({p.get("source") for p in parts}) != 1 or any(
        p.get("kind") != "image" or not p.get("boxes") for p in parts
    ):
        raise ValueError("Rectangles require one page segmented into rows")
    if len({p.get("original") for p in parts}) != 1:
        raise ValueError("The same source appears in more than one part")
    return np.asarray([b for p in parts for b in p["boxes"]], np.int32)


def prepare(tape: Tape, questions, *, keys=None):
    """Construct a training page. None is unknown. The string 'absent' means no answer.

    A bad physical projection is unknown, never a deliberate refusal. Return
    every geometric projection separately for audit, including weak alignments.
    """
    items = list(questions)
    if not items:
        raise ValueError("Supply one or more questions")
    layer = Input("trained") if keys is None else keys
    _, images, lengths = relation.pack(layer, [r.request for r in items])
    x, lines = ink.ribbon(tape)
    grid = None

    def position(value) -> tuple[int, Projection | None]:
        nonlocal grid
        if value is None:
            return -1, None
        if isinstance(value, str) and value == "absent":
            return -2, None
        if isinstance(value, Address):
            if not 1 <= value.length <= ink.MAX_SPAN or not 0 <= value.left < value.right <= len(tape):
                raise ValueError("Invalid answer interval")
            return value.left * ink.MAX_SPAN + value.length - 1, None
        if isinstance(value, Region):
            if grid is None:
                grid = Grid(boxes(tape), lines)
            loc = grid.nearest(value.rectangle)
            return (loc.index if loc is not None and loc.hit else -1), loc
        raise ValueError("Use Address, Region, 'absent' or None")

    checked = [(position(q.first), position(q.second)) for q in items]
    y = np.array([[i, j] for (i, _), (j, _) in checked], dtype=np.int64)
    example = Prepared(x, lines, images, lengths, y)
    example.check()
    return example, [(a, b) for (_, a), (_, b) in checked]


def optimizer(net):
    return torch.optim.AdamW(
        net.parameters(),
        lr=0.001,
        betas=(0.9, 0.97),
        weight_decay=0.03,
        eps=1e-8,
        fused=next(net.parameters()).is_cuda,
    )


def step(net, opt, page: Lesson, index, total, *, together=True, report=True):
    """One supervised step. Reports loss, unscaled gradient norm and optional counts.

    Use a one-based training step index. The caller builds the course, including
    batch membership and label validity, before performing any updates.
    """
    if not 1 <= index <= total:
        raise ValueError("Use a 1-based step within the course")
    if not (page.labels != -1).any():
        raise ValueError("An update needs at least one observed answer or refusal")
    for group in opt.param_groups:
        group["lr"] = rate(index, total)
    opt.zero_grad(set_to_none=True)
    with torch.autocast("cuda", enabled=page.page.page.is_cuda, dtype=torch.bfloat16):
        scores = net(page.page, page.queries).logits
    law = relation.linked(scores, page.page.lines, together, validate=False)
    loss = law.loss(page.labels)
    loss.backward()
    norm = torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
    opt.step()
    metrics = [loss.detach(), norm]
    if report:
        with torch.no_grad():
            chosen = law.best().positions
            present = page.labels >= 0
            absent = page.labels == -2
            good = chosen == page.labels
            for mask in (present, absent):
                pair = mask.all(-1)
                metrics.extend(
                    ((good & mask).sum(), mask.sum(), (good.all(-1) & pair).sum(), pair.sum())
                )
    return torch.stack(metrics).float()
