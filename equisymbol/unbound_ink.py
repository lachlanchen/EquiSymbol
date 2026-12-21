"""Open-set quotation from one visual field.

The frozen reader decides how much evidence there is for an answer.
The optical refinement allocates the occupied mass among actual cuts.
"""

from __future__ import annotations
from copy import copy
from dataclasses import dataclass
import math
import torch
from torch.nn import functional as F
from PIL import Image

from radial.stream_folio import Folio
from . import interval_fibres as cuts, interval_numerics as strict
from . import visual_quotation as visual, visual_calibration as v
from .phrase_execution import Execution, layout
from .quote_or_silence import Verdict
from .reading_session import _frame_or_image
from .visual_cache import identity


COMPONENTS = ("transport", "peak", "any", "copies", "owner", "concentration")
METHODS = COMPONENTS + ("every",) + tuple("zero_" + j for j in COMPONENTS[:-1])


def compare(raw, a, score, g):
    """Return the same proposed location and six natural-log scores.

    Empty fields are invalid at the public input boundary. Real positions
    have owner pairs numbered by (first run, difference in runs).
    """
    width = cuts.W
    first, last = raw.float().unbind(-1)
    free = first[:, 0] + last[:, 0]
    pair = (
        first[:, :, None] + F.pad(last, (0, width - 1)).unfold(1, width, 1)
    ).flatten(1)
    active = (
        torch.zeros_like(pair)
        .scatter_reduce_(1, g.rows, g.allow.float(), "amax")
        .bool()
    )
    restricted = pair.masked_fill(~active, -torch.inf)
    any_odds = restricted.logsumexp(1) - free
    peak = restricted.amax(1) - free
    best = score.argmax(1, keepdim=True)
    local = score.gather(1, best)
    logp = (local - score.logsumexp(1, keepdim=True))[:, 0]
    anchor = g.rows.gather(1, best)
    owner = (pair.gather(1, anchor) + (local - a.gather(1, anchor)))[:, 0] - free
    duplicated = (
        pair.gather(1, g.rows).masked_fill(~g.allow, -torch.inf).logsumexp(1) - free
    )
    values = torch.stack(
        [any_odds + logp, peak, any_odds, duplicated + logp, owner, logp], 1
    )
    return best[:, 0], values


def measure(net, field):
    if net.law != 0:
        raise ValueError("Use the refinement with conserved run mass")
    # Keep the reference prior in the same arithmetic as the original reader.
    with torch.autocast("cuda", enabled=False):
        prior = net.prior(field.words)
        g = cuts.bands(field)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=field.words.is_cuda):
        with strict.scores():
            a, b = net.refine.terms(field, g, prior)
            score, _ = cuts.lift(a, b, g)
    return compare(prior.raw, a, score, g)


class PresenceExecution(Execution):
    """One graph per layout. Only retain scores for the latest request."""

    def __init__(self, net, lexicon, *, capture=False):
        self.saved = {}
        self.latest = None
        super().__init__(net, lexicon, capture=capture)
        self.bytes += sum(t.numel() * t.element_size() for t in self.saved.values())

    def _read(self, field):
        best, values = measure(self.net, field)
        self.eager = values
        return torch.stack([best.float(), values[:, -1].exp()], 1).flatten()

    def _record(self, t, p, lane):
        replay = super()._record(t, p, lane)
        self.saved[t, p] = self.eager
        return replay

    @torch.inference_mode()
    def __call__(self, *args):
        self.latest = None
        result = super().__call__(*args)
        matrix = self.saved[layout(*self.last_layout)] if self.buffers else self.eager
        scores = dict(zip(COMPONENTS, matrix[0].tolist(), strict=True))
        if not all(map(math.isfinite, scores.values())):
            raise ArithmeticError("Nonfinite evidence")
        self.latest = scores
        return result

    def take(self):
        item, self.latest = self.latest, None
        if item is None:
            raise RuntimeError("A fresh read is required")
        return item


def decisions(group, scores, limits):
    if (
        group not in (0, 1)
        or set(limits) != set(scores)
        or set(scores) != set(COMPONENTS)
    ):
        raise ValueError("Incomplete rule")
    return {
        **{k: v.allow(scores[k], limits[k][group]) for k in COMPONENTS},
        "every": True,
        **{"zero_" + k: v.allow(scores[k], 0.0) for k in COMPONENTS[:-1]},
    }


def calibrate(values, hits, assigned):
    details = {
        k: v.quantiles([row[k] for row in values], hits, assigned) for k in COMPONENTS
    }
    return {k: [x["cut"] for x in rows] for k, rows in details.items()}, details


@dataclass(frozen=True)
class Decision:
    group: int
    scores: dict
    choices: dict
    verdict: Verdict

    @property
    def answer(self):
        return self.verdict.answer


def decide(view, attention, group, limits):
    proposal = view.answer(attention)
    scores = attention.take()
    choices = decisions(group, scores, limits)
    verdict = Verdict(
        proposal, choices["transport"], scores["transport"], limits["transport"][group]
    )
    return Decision(group, scores, choices, verdict)


class Reader:
    """Use the unaltered camera, mark register, compositor and quotation pen."""

    observe = visual.Reader.observe
    question = visual.Reader.question

    def __init__(self, model, profile, limits, *, capture=False):
        old = model.attention
        if old.net.law != 0 or old.buffers or not model.sparse:
            raise ValueError("Open the original Conserve camera without capture first")
        self.rule = profile
        self.limits = limits
        self.net = copy(model)
        self.net.attention = PresenceExecution(old.net, old.lexicon, capture=capture)
        self.net.aux_bytes += self.net.attention.bytes - old.bytes
        self.index = {identity(g): v.key(g) for g in model.register}

    @torch.inference_mode()
    def read(self, question, source):
        photo = isinstance(source, Image.Image) or (
            isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
        )
        value = _frame_or_image(source) if photo else source
        if photo and not isinstance(value, Folio):
            view, group = self.observe(question, value)
        else:
            view = self.net.separated(question, value)
            group = self.rule.assign(view.question)
        return decide(view, self.net.attention, group, self.limits)
