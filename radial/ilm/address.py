"""Ask for a relation using pictured keys. Return each original interval or absence."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

import numpy as np
import torch
from safetensors.torch import load
from . import ink, point
from .language import Input, Tape, Reply
from .paper import BookInput


@dataclass(frozen=True)
class Choice:
    """The model probability describes one address or absence. It is uncalibrated."""

    position: tuple[int, int] | None
    probability: float
    absent_probability: float
    answer: Reply | None

    def verify(self, source):
        if self.position is None:
            return self.answer is None
        if self.answer is None or self.answer.copy is None:
            return False
        original = ink.lift(source, *self.position)
        return (
            original.visual == self.answer.visual
            and original.copy == self.answer.copy
            and self.answer.copy.apply(source).visual == original.visual
        )


@dataclass(frozen=True)
class Responses:
    source: str
    request: str
    first: Choice
    second: Choice

    @property
    def present(self):
        return self.first.position is not None and self.second.position is not None


def output(tape, i, p, empty):
    where = point.decode(i)
    return Choice(where, float(p), float(empty), None if where is None else ink.lift(tape, *where))


def scores(model, x, line, queries, lengths, *, suppress=False):
    """Numerical interface. One page, one to four queries. No labels or candidate list."""
    if (
        x.shape != (len(line), ink.SIZE)
        or not 0 < len(line) <= 262144
        or np.any(np.diff(line) < 0)
        or np.min(line) < 0
    ):
        raise ValueError("Use a complete field with ordered line labels")
    if not 1 <= len(queries) <= 4 or queries.shape != (len(lengths), ink.MAX_KEY, ink.SIZE):
        raise ValueError("One to four premeasured keys")
    if (
        np.min(lengths) < 1
        or np.max(lengths) > ink.MAX_KEY
        or x.dtype != np.uint8
        or queries.dtype != np.uint8
    ):
        raise ValueError("Invalid visual key lengths or samples")
    device = next(model.parameters()).device

    def t(v):
        return torch.as_tensor(v, device=device)[None]

    image = point.Field(t(x), t(line))
    prompts = point.Request(t(np.zeros_like(queries) if suppress else queries), t(lengths))
    with torch.inference_mode():
        logits = model(image, prompts).logits[0].float()
        posterior = torch.softmax(logits, dim=-1)
        i = point.indices(logits)
        best = posterior.amax(-1)
        if not torch.isfinite(best).all().item():
            raise ArithmeticError("Nonfinite response")
        return i.cpu().numpy(), best.cpu().numpy(), posterior[..., -1].cpu().numpy()


class Field:
    """Cache a measured full page for repeated queries. No candidate list."""

    def __init__(self, reader, tape):
        self.reader = reader
        self.tape = tape
        self.x, self.line = ink.ribbon(tape)

    def ask(self, question):
        return self.many([question])[0]

    def many(self, questions):
        shown = [self.reader.question(q) for q in questions]
        replies = []
        for i in range(0, len(shown), 4):
            part = shown[i : i + 4]
            x = np.zeros((len(part), ink.MAX_KEY, ink.SIZE), np.uint8)
            lengths = np.array([len(p) for p in part], dtype=np.int32)
            for j, p in enumerate(part):
                x[j, : len(p)] = ink.key(p.cells)
            idx, prob, empty = scores(self.reader.model, self.x, self.line, x, lengths)
            for p, ii, pp, ee in zip(part, idx, prob, empty, strict=True):
                answers = [output(self.tape, int(k), v, w) for k, v, w in zip(ii, pp, ee, strict=True)]
                replies.append(Responses(self.tape.fingerprint, p.visual.fingerprint, *answers))
        return replies


class Reader:
    """Use the trained press for keys. Raw page photos are segmented automatically."""

    def __init__(self, model, *, layer=None, keys=None):
        self.model = model.eval()
        self.layer = layer if layer is not None else BookInput(press="trained")
        self.keys = keys if keys is not None else Input("trained")

    @classmethod
    def load(cls, file, pin, *, device="cpu", **options):
        with Path(file).open("rb") as f:
            raw = f.read(2**20 + 1)
        if len(raw) > 2**20 or sha256(raw).hexdigest() != pin:
            raise ValueError("Require an authenticated visual address model")
        state = load(raw)
        model = point.Point("axes" in state)
        model.load_state_dict(state, strict=True)
        if not all(torch.isfinite(t).all().item() for t in model.parameters()):
            raise ValueError("Nonfinite weights")
        return cls(model.to(device), **options)

    def question(self, x):
        v = x if isinstance(x, Tape) else self.keys.stream(x)
        if not 1 <= len(v) <= ink.MAX_KEY:
            raise ValueError(f"Use a key of 1 through {ink.MAX_KEY} picture cells")
        return v

    def page(self, *parts):
        return Field(self, self.layer.stream(*parts))

    def locate(self, question, page):
        return self.page(page).ask(question)
