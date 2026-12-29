"""Transfer the expected foreground area of each detected glyph to a visual grid.

The detector and writer keep separate alphabets. Their only new shared input
is a scalar per image cell. The input RGB bytes are unchanged.
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import torch
from torch import nn

from equisymbol.visual_dialogue import network as n, prompt, reading_field, sightline
from . import companion, glance, pages

BLOCKS = 6
RANK = 16
SEED = 512081
LIMIT = 256
BUDGET = 896
WIDTH = 4096


def intersections(a, b, s, t, lo, hi, edges):
    """For each mark, fraction of its width or height sent to each cell.

    Clip in destination coordinates before inverting the affine map. An
    off-page strip has no preimage on the original sheet.
    """
    edges = np.asarray(edges).clip(lo, hi)
    x = s + (edges - lo) * ((t - s) / (hi - lo))
    return (
        np.maximum(
            0,
            np.minimum(b[:, None], x[None, 1:]) - np.maximum(a[:, None], x[None, :-1]),
        )
        / (b - a)[:, None]
    )


@dataclass(frozen=True)
class Field:
    counts: np.ndarray
    foreground: np.ndarray

    @property
    def mean(self):
        denominator = float(self.counts.sum())
        return float(self.foreground.sum()) / denominator if denominator else 0.0

    def signal(self):
        s = (self.foreground - self.mean * self.counts) / (1.0 + self.counts)
        # Remove only machine noise at the zero of the centered estimate.
        s[np.abs(s) < 1e-14] = 0
        return s.reshape(-1).astype("<f4")

    def describe(self):
        return dict(
            shape=list(self.counts.shape),
            prior=self.mean,
            covered=float(self.counts.sum()),
            foreground=float(self.foreground.sum()),
            signal=identity(self.signal()),
        )


def identity(scores):
    return pages.sha(np.asarray(scores, "<f4").tobytes())


def transport(frames, probability, plan, shape):
    boxes = np.asarray(frames, dtype=np.float64)
    p = np.asarray(probability, dtype=np.float64)
    h, w = shape
    if (
        p.ndim != 1
        or not 1 <= h * w <= BUDGET
        or min(h, w) < 1
        or boxes.shape != (len(p), 4)
        or not np.all((0 <= p) & (p <= 1))
        or not np.all(boxes[:, 2:] > boxes[:, :2])
        or np.any(boxes[:, :2] < 0)
        or np.any(boxes[:, 2:] > plan.size)
    ):
        raise ValueError("Bad image footprints or weights")
    a, b, r, d = boxes.T
    total = np.zeros((h, w), np.float64)
    target = np.zeros_like(total)
    if plan.bands:
        width, height = glance.WIDTH, glance.ROW * glance.SLOTS
        placements = plan.placements()
    else:
        width, height = plan.size
        full = (0, 0, width, height)
        placements = [(full, full)]
    ex = np.linspace(0, width, w + 1)
    ey = np.linspace(0, height, h + 1)
    for (x, y, u, v), (left, top, right, bot) in placements:
        use = (u > a) & (v > b) & (x < r) & (y < d)
        if not np.any(use):
            continue
        horizontal = intersections(a[use], r[use], x, u, left, right, ex)
        vertical = intersections(b[use], d[use], y, v, top, bot, ey)
        total += vertical.T @ horizontal
        target += vertical.T @ (horizontal * p[use, None])
    if not (
        total.sum() <= len(p) + 1e-7
        and np.all((target >= 0) & (target <= total + 1e-9))
    ):
        raise ArithmeticError("A visual region received impossible area")
    return Field(total, target)


@dataclass(frozen=True)
class Input:
    picture: object
    question: object
    field: Field
    plan: glance.Plan


def arrange(page, question, boxes, posterior):
    plan = glance.choose(page.size, boxes, posterior)
    picture = plan.render(page)
    shape = reading_field.grid(picture.size, BUDGET)
    field = transport(boxes, posterior, plan, shape)
    return Input(picture, question, field, plan)


def from_reply(reply):
    reply.source.validate()
    reply.question.validate()
    return arrange(
        reply.source.picture,
        reply.question.picture,
        reply.source.boxes,
        reply.posterior[:, 0],
    )


def position(query):
    """Place only the first image. The question is a separate image run."""
    if len(query.planes) != 2:
        raise ValueError("Need a document and a question")
    size = query.planes[0].length
    start = query.ids.index(prompt.IMAGE_ID)
    if (
        tuple(query.ids[start : start + size]) != (prompt.IMAGE_ID,) * size
        or query.ids[start + size] == prompt.IMAGE_ID
    ):
        raise ValueError("Unexpected image run")
    return slice(start, start + size)


def align(query, signal, width=None):
    image = position(query)
    width = len(query.ids) if width is None else width
    values = np.asarray(signal, dtype=np.float32)
    if (
        values.shape != (query.planes[0].length,)
        or not width >= len(query.ids)
        or not np.all(np.abs(values) <= 1)
    ):
        raise ValueError("Bad visual signal")
    a = np.zeros(width, np.float32)
    a[image] = values
    return a


def transfer(states, weights, direction):
    if (
        states.ndim != 3
        or states.shape[:2] != weights.shape
        or direction.shape != (states.shape[-1],)
    ):
        raise ValueError("Mismatched boundary states and field")
    base = states.float()
    step = base.square().mean(dim=-1).sqrt() * weights
    return (base + step[..., None] * direction).to(states.dtype)


class Change(nn.Module):
    """The page-only shift happens once. Learned factors run at every step."""

    def __init__(self, trunk, kind):
        super().__init__()
        if kind not in ("image", "field"):
            raise ValueError("Unsupported update")
        self.kind = kind
        self.branch = n.Update(trunk, blocks=BLOCKS, rank=RANK)
        self.vector = nn.Parameter(torch.zeros(WIDTH)) if kind == "field" else None

    def modify(self, x, weight):
        return transfer(x, weight, self.vector) if self.vector is not None else x

    @contextmanager
    def receive(self, trunk, weights):
        first = trunk.language_model.layers[self.branch.begin]
        applied = 0

        def add(_mod, args):
            nonlocal applied
            x = args[0]
            if applied:
                if x.size(1) != 1:
                    raise RuntimeError("Second prompt on an occupied path")
                return None
            if weights.shape != x.shape[:2]:
                raise RuntimeError("Unaligned grid")
            applied += 1
            return (self.modify(x, weights), *args[1:])

        with self.branch.apply_to(trunk):
            handle = first.register_forward_pre_hook(add)
            try:
                yield
                if applied != 1:
                    raise RuntimeError("No visual prompt reached the writer")
            finally:
                handle.remove()


def signal_version(weights, version):
    w = np.asarray(weights, dtype="<f4")
    if version == "on":
        return w
    if version == "off":
        return np.zeros_like(w)
    if version == "moved":
        return np.roll(w, len(w) // 2)
    raise ValueError("Unknown signal")


@torch.inference_mode()
def write(writer, prepared, change=None, *, version="on"):
    """One newly generated answer, with a fresh cache and no answer key."""
    from contextlib import nullcontext

    net = writer.net
    device = net.lm_head.weight.device
    if change is not None and (
        change.training or any(p.requires_grad for p in change.parameters())
    ):
        raise ValueError("Use a frozen update")
    if version != "on" and (change is None or change.vector is None):
        raise ValueError("Signal controls require a field")
    tic = perf_counter()
    target, grids = companion.compile_images(
        writer.proc, prepared.picture, prepared.question, BUDGET
    )
    if grids[0] != list(prepared.field.counts.shape):
        raise ArithmeticError("Changed visual grid")
    used = version if change is not None and change.vector is not None else "off"
    weights = signal_version(prepared.field.signal(), used)
    line = torch.as_tensor(align(target, weights)[None], device=device)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    with change.receive(net.model, line) if change is not None else nullcontext():
        response = sightline.write(net, target, LIMIT, None)
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    end = perf_counter()
    h, w = grids[0]
    u, v = grids[1]
    result = dict(
        writer="ink" if change is None else change.kind,
        version=used,
        limit=LIMIT,
        budget=BUDGET,
        grids=grids,
        page_positions=h * w,
        question_positions=u * v,
        prompt_positions=len(target.ids),
        view=pages.identity(prepared.picture),
        question=pages.identity(prepared.question),
        signal=identity(weights),
        seconds=dict(
            planning=0.0, encode=start - tic, respond=end - start, total=end - tic
        ),
    )
    return companion.Written(response, result, prepared.picture)
