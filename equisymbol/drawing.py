"""Likelihood of a specified sequence of single-glyph drawings and a stop.

For a reply that can also be copied, this is one route through the writer.
A cost for this route is an upper bound on the surprise of the returned ink.
The computation never projects a mark to a name or feeds back a class ID.
"""

from __future__ import annotations
from dataclasses import dataclass
from math import fsum, log

import torch
from radial import glyph_law as shapes, stream_written_page as native
from radial.stream_folio import Folio

motor = native.pen


@dataclass(frozen=True)
class Program:
    """One conditional action cost per glyph and one more for HALT, in bits."""

    action: tuple[float, ...]
    ink: tuple[float, ...]

    @property
    def bits(self):
        return fsum(self.action + self.ink)


class MissingPicture(ValueError):
    """At least one cell cannot be drawn by the installed categorical head."""


def _ink_cost(head, vectors, ids, exact_check):
    from radial.glyph_law import DIRECT, FAN

    def nll(scores, column):
        return -scores.double().log_softmax(-1).gather(1, column[:, None]).squeeze(1)

    if isinstance(head, shapes.Shared):
        tail = ids >= DIRECT
        group, slot = (
            (ids - DIRECT).clamp_min(0).div(FAN, rounding_mode="floor"),
            (ids - DIRECT).clamp_min(0) % FAN,
        )
        result = nll(head.root(vectors).float() + head.bias, torch.where(tail, group + DIRECT, ids))
        children = head.inside(head.project(vectors), group)
        result = result + torch.where(tail, nll(children, slot), 0.0)
    elif isinstance(head, shapes.Dense):
        result = nll(head.rows(vectors).float(), ids)
    else:
        raise TypeError("A categorical drawing head is required")
    if exact_check:
        complete = head.log_distribution(vectors)
        other = -complete.gather(1, ids[:, None])[:, 0]
        gap = (other.double() - result).abs().max() / log(2)
        error = (complete.double().exp().sum(-1) - 1).abs().max()
        if not (gap < 0.0001 and error < 0.0001):
            raise ArithmeticError("Conditional and exhaustive scores disagree")
        return result / log(2), (float(gap), float(error))
    return result / log(2), None


@torch.inference_mode()
def score_memory(model, memory, programs, *, verify=False):
    """Score a batch of canonical pictures using their bank offsets.

    Memory must contain one encoded page per program. Padding is never
    scored. A zero-length drawing consists of exactly one HALT action.
    Returns Programs and optionally maximum per-step audit discrepancies.
    """
    head = model.paint
    if not isinstance(head, (shapes.Dense, shapes.Shared)):
        raise TypeError("Use Dense or Shared weights")
    if model.training or not programs or len(memory.visible) != len(programs):
        raise ValueError("One program per page, in evaluation mode")
    if any(type(i) is not int or i < 0 or i >= head.total for p in programs for i in p):
        raise ValueError("Invalid picture index")
    width = max(map(len, programs)) + 1
    if width > model.cfg.groups:
        raise ValueError("Insufficient history capacity, including the stop")
    device = memory.visible.device
    lens = torch.tensor(list(map(len, programs)), device=device)
    steps = torch.arange(width, device=device)[None, :]
    names = torch.tensor(
        [list(row) + [0] * (width - len(row)) for row in programs], device=device, dtype=torch.long
    )
    draw = steps < lens[:, None]
    action = torch.where(draw, motor.DRAW, motor.HALT)
    pixels = head.bank[names].float().div(255.0)
    ink = pixels.masked_fill(~draw[:, :, None], 0.0)[:, :, None, :].expand(-1, -1, 3, -1)
    event = torch.where(draw, motor.INK, motor.CLOSED)
    history = motor.Canvas(ink, event, draw.long()).shift()
    hidden, _ = model.decode(memory, history)
    logp = model.verbs(memory, hidden).double().log_softmax(-1)
    verbs = -logp.gather(-1, action[:, :, None]).squeeze(-1) / log(2)
    ids = names[draw]
    scores = []
    errors = []
    if ids.numel():
        signals = model.stroke(hidden[draw])
        for begin in range(0, len(ids), 256):
            sl = slice(begin, begin + 256)
            cost, audit = _ink_cost(head, signals[sl], ids[sl], verify)
            scores.append(cost)
            if audit is not None:
                errors.append(audit)
        all_scores = torch.cat(scores).tolist()
    else:
        all_scores = []
    rows = []
    j = 0
    for plan, costs in zip(programs, verbs.tolist(), strict=True):
        i = j + len(plan)
        rows.append(Program(tuple(costs[: len(plan) + 1]), tuple(all_scores[j:i])))
        j = i
    return rows, dict(
        bits=max((e[0] for e in errors), default=0.0),
        normalization=max((e[1] for e in errors), default=0.0),
        checked=len(all_scores) if verify else 0,
    )


class DrawLaw:
    """Read actual 16 by 16 drawings using one installed writer.

    Pass a pipeline from equisymbol.writer.load. Input and target are
    Folios of visual cells. A nonbank target is outside this *drawing*
    law even if the writer could lift it from a source page.
    """

    def __init__(self, pipeline):
        self.writer = pipeline.writer.writer
        bank = self.writer.model.paint
        if not isinstance(bank, (shapes.Dense, shapes.Shared)):
            raise TypeError("Pass a pipeline with a categorical drawing head")
        self.device = bank.bank.device
        self.index = {row.tobytes(): i for i, row in enumerate(bank.bank.cpu().numpy())}
        if len(self.index) != bank.total:
            raise ValueError("The bank must contain distinct physical pictures")

    @torch.inference_mode()
    def score(self, question: Folio, target: Folio, *, passage: Folio | None = None):
        try:
            indexes = [self.index[native.read_bytes(cell)] for cell in target.cells]
        except (ValueError, KeyError) as exc:
            raise MissingPicture("Each target must be an exact picture from the drawing bank") from exc
        page = native.Page.query(
            question.strip_labels(), passage=None if passage is None else passage.strip_labels()
        )
        v = native.observe(self.writer.camera, [page], self.device)
        model = self.writer.model
        memory = model.encode(v.pixels, v.roles)
        return score_memory(model, memory, [indexes])[0][0]
