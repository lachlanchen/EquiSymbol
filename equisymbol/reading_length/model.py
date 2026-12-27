"""Causal writing with exact predictive mass on unfinished source spans."""

import math
import torch
from torch import nn
from torch.nn import functional as F
from typing import NamedTuple

from equisymbol.reading_on import model as m, filter as filt
from . import law


class State(NamedTuple):
    free: torch.Tensor
    # Pending[b,i,j] carries the probability of j+1 pictures left starting at i.
    pending: torch.Tensor


def initial(x, width=law.LIMIT):
    t = torch.zeros((*x.shape, width), device=x.device, dtype=torch.float32)
    return State(t.new_ones(len(x)), t)


def decide(x, state, draw, segment, sites, forced=None):
    """Resolve the visible mode or condition on a supplied visible picture."""
    ready = state.free[:, None]
    fresh = ready * draw
    jumps = ready[..., None] * segment
    proposed = state.pending + jumps
    copied = proposed.sum(-1)
    carried = state.pending.sum(-1)
    prob = F.pad(fresh, (0, sites - draw.size(-1))).scatter_add(-1, x, copied)
    if forced is None:
        mass, word = prob.max(-1)
        if sites > draw.size(-1):
            tied = (prob.gather(1, x) == mass[:, None]) & (x > 0)
            site = tied.int().argmax(1, keepdim=True)
            own = x.gather(1, site)[:, 0]
            word = torch.where(word < draw.size(-1), word, own)
    else:
        word = forced
        mass = prob.gather(1, forced[:, None])[:, 0]
    match = (x == word[:, None]) & (x > 0)
    done = fresh.gather(1, word.clamp_max(draw.size(-1) - 1)[:, None])[:, 0] * (
        word < draw.size(-1)
    )
    moved = proposed * match[..., None]
    boundary = done + moved[:, :, 0].sum(-1)
    # Normalize after aggregation, without subtracting a nearly certain continuation.
    still = F.pad(moved[:, :-1, 1:], (0, 1, 1, 0))
    norm = boundary + still.sum((1, 2))
    updated = State(boundary / norm, still / norm[:, None, None])
    point, jump_pos = (jumps.sum(-1) * match).max(-1)
    continued, old_pos = (carried * match).max(-1)
    best, route = torch.stack([done, point, continued], -1).max(-1)
    pos = torch.where(route == 0, -1, torch.where(route == 1, jump_pos, old_pos))
    # Carried mass supporting the emitted mark, before conditioning.
    certificate = (carried * match).sum(-1)
    action = torch.stack(
        (word, route, pos, mass, best, done, prob.sum(-1), certificate), -1
    )
    return action, updated, prob


def base(logits, sites, gates, durations, available, short):
    draws, _, _ = filt.proposal(logits, sites, gates, False)
    p = sites.softmax(-1)
    scale = (1 - filt.SMOOTH) * gates[:, 0].sigmoid()
    if short:
        return draws, (scale[:, None] * p)[:, :, None]
    d = law.duration(durations)
    z = law.partition(p, d, available)
    span = torch.arange(d.size(1), device=p.device)
    pair = p[:, :, None] * d[:, None, :]
    good = span[None, None, :] < available[:, :, None]
    return draws, (pair * good / z[..., None]) * scale[:, None, None]


class Length(m.Writer):
    def __init__(self, n):
        super().__init__(n, "follow")
        self.duration = nn.Linear(m.D, law.LIMIT)
        nn.init.zeros_(self.duration.weight)
        with torch.no_grad():
            self.duration.bias.copy_(torch.arange(law.LIMIT) * math.log(0.85))

    def readout(self, h, pointer):
        return (*super().readout(h, pointer), self.duration(h).float())

    def forward(self, basis, x, y, encoded, accelerated=True):
        """One joint value per row including terminal mass."""
        prior = F.pad(y[:, :-1], (1, 0))
        g, j, gates, d = self.scores(basis, prior, x, self.prepare(encoded))
        edge = law.probabilities(x, y, g, j, gates[:, :, 0], d)
        length = (y > 0).sum(-1) + 1
        return law.likelihood(law.log_edges(edge), length, accelerated)

    @torch.inference_mode()
    def generate(
        self, basis, x, encoded, limit=m.LIMIT, cache=True, short=False, pending=None
    ):
        if (
            self.training
            or x.shape[1] > 512
            or not 1 <= limit <= m.LIMIT
            or (x <= 0).all(1).any()
        ):
            raise ValueError("Use a nonempty source within the model limits")
        mem = self.prepare(encoded)
        available = law.limits(x)
        belief = initial(x, 1 if short else law.LIMIT)
        kv = [[] for _ in self.decode] if cache else None
        prior = torch.zeros((len(x), 1), device=x.device, dtype=torch.long)
        alive = torch.ones_like(prior[:, 0], dtype=torch.bool)
        path = []
        for i in range(limit + 1):
            scores = self.scores(basis, prior, x, mem, i if cache else 0, kv)
            g, spans = base(*(t[:, -1] for t in scores), available, short)
            if pending is not None:
                pending.append(belief.pending)
            action, belief, _ = decide(x, belief, g, spans, len(basis))
            path.append(action)
            word = action[:, 0].long()
            prior = word[:, None] if cache else torch.cat((prior, word[:, None]), 1)
            alive = alive & (word != 0)
            if (i + 1) % 4 == 0 and not alive.any():
                break
        return torch.stack(path, 1)
