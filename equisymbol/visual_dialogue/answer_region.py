"""Point to pixels in the source before answering a pictured question.

The two observations are optical log evidence before and after the question.
No candidate answers enter the spatial prediction. The grid is the transformer's
own merged visual grid. In particular cells are not OCR boxes.
"""

from __future__ import annotations
from contextlib import ExitStack
from dataclasses import dataclass
import numpy as np
import torch
from . import reading_field as field, ink_writer, prompt

BUDGET = 512
HEADS = 1152
ARMS = ("position", "before", "after", "paired", "independent")
MAIN = "paired"
GAIN = 1.5
STEPS = 96


def axes(size, hw):
    def axis(pixels, n):
        if n <= 0 or pixels <= 0:
            raise ValueError("Empty page or grid")
        return (np.arange(1, 2 * pixels, 2, dtype=np.int64) * n) // (2 * pixels)

    width, height = size
    h, w = hw
    return axis(height, h), axis(width, w)


def occupancy(mask, hw):
    """Associate every original pixel centre to exactly one cell."""
    mask = np.asarray(mask)
    if mask.dtype != np.bool_ or mask.ndim != 2:
        raise ValueError("Supply a binary mask")
    rows, cols = axes(mask.shape[::-1], hw)
    h, w = hw
    address = (rows[:, None] * w + cols).ravel()
    n = np.bincount(address, minlength=h * w)
    if np.any(n == 0):
        raise ValueError("Each training site must receive at least one pixel")
    return (np.bincount(address[mask.ravel()], minlength=h * w) / n).reshape(h, w)


def expand(sites, size):
    y, x = axes(size, sites.shape)
    return sites[np.ix_(y, x)]


def position(hw):
    h, w = hw
    y, x = np.mgrid[0:h, 0:w]
    x = (2 * x + 1) / w - 1
    y = (2 * y + 1) / h - 1
    return np.stack((np.ones_like(x), x, y, x * x, y * y), axis=-1)


def coupling(m):
    v = np.zeros_like(m)
    v[..., :-1, :] += m[..., 1:, :]
    v[..., 1:, :] += m[..., :-1, :]
    v[..., :, :-1] += m[..., :, 1:]
    v[..., :, 1:] += m[..., :, :-1]
    return v * 0.25


def centre(s):
    h, w = s.shape
    box = np.pad(s, 1)
    count = np.pad(np.ones_like(s), 1)

    def total(x):
        return sum(x[r : r + h, c : c + w] for r in range(3) for c in range(3))

    return s - total(box) / total(count)


def sigmoid(x):
    # Magnitudes >746 round to zero in the smaller tail.
    small = np.exp(-np.abs(x))
    return np.where(x >= 0, 1.0, small) / (1.0 + small)


@dataclass(frozen=True)
class Predicted:
    probability: np.ndarray
    residual: float
    rounding: float

    @property
    def mask(self):
        return self.probability >= 0.5

    @property
    def ambiguous(self):
        return np.abs(self.probability - 0.5) <= 4 * (self.residual + self.rounding)


def equilibrium(b, coupled=True):
    b = np.asarray(b, np.float64)
    if b.ndim != 2 or not b.size or not np.isfinite(b).all():
        raise ValueError("Require finite fields")

    def apply(p):
        return sigmoid(b + GAIN * coupling(2 * p - 1))

    p = sigmoid(b)
    if coupled:
        for _ in range(STEPS):
            p = apply(p)
    residual = float(np.max(np.abs(apply(p) - p))) if coupled else 0.0
    # Diagnostic numerical allowance per update, separate from the 4 times
    # residual theorem in exact arithmetic. The input to this solver is b.
    return Predicted(
        p, residual, 64 * np.finfo(np.float64).eps * (1 + float(np.max(np.abs(b))))
    )


def length(arm):
    if arm not in ARMS:
        raise ValueError("Unknown spatial model")
    return 5 if arm == "position" else 5 + 2 * HEADS


def unpack(coeff, arm):
    x = np.asarray(coeff, dtype=np.float64)
    if x.shape != (length(arm),) or not np.isfinite(x).all():
        raise ValueError("Invalid model")
    return x


def evidence(obs, hw, coeff, arm):
    w = unpack(coeff, arm)
    b = position(hw) @ w[:5]
    if arm == "position":
        return b
    raw = np.asarray(obs)
    n = b.size
    if (
        raw.shape != (2, n, HEADS)
        or raw.dtype != np.float16
        or not np.isfinite(raw).all()
    ):
        raise ValueError("Wrong optical representation")
    u, v = raw.astype(np.float64)
    a, k = w[5:].reshape(2, HEADS)
    if arm in ("before", "after"):
        z = u if arm == "before" else v
        b += (z @ a).reshape(hw) + centre((z @ k).reshape(hw))
    else:
        b += (u @ a + (v - u) @ k).reshape(hw)
    return b


def solve(obs, hw, coeff, arm=MAIN, *, cut=False):
    return equilibrium(evidence(obs, hw, coeff, arm), arm != "independent" and not cut)


def coefficients(path):
    from safetensors.numpy import load_file

    params = load_file(str(path))
    if set(params) != set(ARMS):
        raise ValueError("Missing or extra model")
    return {a: unpack(params[a], a) for a in ARMS}


def request(processor, photo, question, *, typed=False):
    """Place the first page and full question in one visual sequence."""
    line = question.lexical(processor.tokenizer) if typed else None
    if typed and not line:
        raise ValueError("A typed control requires lossless text")
    images = [field.plane(processor, photo, BUDGET)]
    if not typed:
        images.append(prompt.Plane.prepare(processor, question.picture(), prompt.ASK))
    ids = prompt.script(
        processor.tokenizer,
        prompt.roles(line, True, not typed),
        [im.length for im in images],
    )
    return prompt.Prompt(ids, tuple(images))


@dataclass(frozen=True)
class FirstFrame:
    """Hook address in a possibly longer prompt. Never used as a forward input."""

    ids: tuple
    planes: tuple


@torch.inference_mode()
def scan(net, req, *, answer=True, limit=32, before_feedback=None):
    if net.training or len(req.planes) not in (1, 2):
        raise ValueError("Require one photograph with a request")
    hw = field.shape(req.planes[0])
    n = hw[0] * hw[1]
    if not 1 <= n <= BUDGET:
        raise ValueError("Photograph exceeds site budget")
    with ExitStack() as hooks:
        tape = hooks.enter_context(
            field.observe(net, FirstFrame(req.ids, req.planes[:1]))
        )
        if answer:

            def after(turn, logits):
                if turn == 0:
                    hooks.close()

            (reply,) = ink_writer.write(
                net, [req], limit=limit, inspect=after, before_feedback=before_feedback
            )
        else:
            args, _, _ = prompt.batch(
                net.model, [req], device=net.model.device, pad_left=True
            )
            net.model(**args, use_cache=True)
            reply = None
    obs = field.project(tape)[0]
    if tuple(obs.shape) != (2, n, HEADS):
        raise RuntimeError("Incompatible backbone")
    return reply, obs.cpu().numpy(), hw
