"""Measure support for the region chosen by a frozen phrase reader.

The readout has no path to the region scores. It sees the same contextual
states and the barycentre of the entire distribution of candidate quotations.
"""

from __future__ import annotations

from typing import NamedTuple

import torch
from torch import nn
import torch.nn.functional as F

from .phrase_execution import Execution
from .phrase_reader import D, Field, INTERVAL


VECTORS = 6
SCALARS = 6
WIDTH = D * VECTORS + SCALARS
TRUTH = ("correct", "missed", "absent")


def participation(probability: torch.Tensor) -> torch.Tensor:
    """Expected contribution of each mark to the mean of a sampled region.

    P[b,i,j] is the probability of [i,i+j+1). Terms beyond the right
    margin must already be zero. Each admissible region casts one vote.
    A reverse diagonal sum collects the final (inclusive) contributions
    at a mark, without floating atomic adds or a region-by-mark array.
    """
    b, t, w = probability.shape
    span = torch.arange(1, w + 1, device=probability.device)
    rate = probability / span
    # Last for t is rate[t,0] + rate[t-1,1] + ... + rate[t-w+1,w-1].
    padded = F.pad(rate.flip(-1), (0, 0, w - 1, 0))
    last = padded.unfold(1, w, 1).diagonal(dim1=2, dim2=3).sum(-1)
    after = F.pad(last[:, :-1], (1, 0))
    return (rate.sum(-1) - after).cumsum(-1)


class Reading(NamedTuple):
    site: torch.Tensor
    concentration: torch.Tensor
    features: torch.Tensor


def features(field: Field, owner, x, score) -> Reading:
    """One row per question. No reference regions or strings are inputs."""
    size = field.sizes
    b, t = owner.shape
    winner = score.argmax(-1, keepdim=True)
    best = score.gather(1, winner)
    ln = best - score.logsumexp(-1, keepdim=True)
    prob = score.softmax(-1).view(b, t, INTERVAL)
    mass = participation(prob)
    first = winner // INTERVAL
    width = winner % INTERVAL + 1
    pos = torch.arange(t, device=score.device)[None, :]
    q = pos.lt(size[:, :1]).float() / size[:, :1]
    chosen = (pos.ge(first) & pos.lt(first + width)).float() / width
    # Expanded mark states, never one state vector per candidate region.
    values = x.float().gather(1, owner[..., None].expand(-1, -1, D))
    masks = torch.stack([q, chosen, mass], 1)
    question, answer, expected = torch.bmm(masks, values).unbind(1)
    # Keep vector norms in a common range across print and batch lengths.
    z = torch.stack(
        [x[:, 0].float(), question, answer, expected, (question - answer).abs(), question * answer], 1
    )
    context = F.layer_norm(z, (D,)).flatten(1)
    runner = score.topk(2, dim=1).values[:, 1:]
    gap = (best - runner).clamp(0, 32)
    entropy = -torch.xlogy(prob, prob).sum((1, 2))[:, None]
    length = torch.cat([size, width], 1).float().log()
    scalars = torch.cat([ln, gap, entropy, length], 1)
    return Reading(winner[:, 0], ln.exp()[:, 0], torch.cat([context, scalars], 1))


@torch.no_grad()
def observe(reader, field: Field) -> Reading:
    """Evaluate the unmodified reader once. Match its native autocast boundary."""
    if reader.training or len(reader.extra):
        raise ValueError("Use the frozen inference reader")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=field.words.is_cuda):
        owner, active, cells = reader.features(field)
        x = reader.context(field, owner, cells, 0)
        score = reader.pick(field, x, cells, owner, active)
    return features(field, owner, x, score)


class Support(nn.Module):
    """Log odds of a correct quotation versus an unsupported question."""

    def __init__(self, *, scalar=False):
        super().__init__()
        self.scalar = scalar
        self.register_buffer("centre", torch.zeros(SCALARS))
        self.register_buffer("scale", torch.ones(SCALARS))
        self.net = nn.Sequential(
            nn.Linear(WIDTH, 128),
            nn.LayerNorm(128),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(128, 64),
            nn.LayerNorm(64),
            nn.GELU(),
            nn.Dropout(0.2),
            nn.Linear(64, 3),
        )

    @torch.no_grad()
    def normalize(self, training):
        y = training[:, -SCALARS:].float()
        self.centre.copy_(y.mean(0))
        self.scale.copy_(y.std(0, unbiased=False).clamp_min(1e-4))

    def forward(self, row):
        v, s = row.split((D * VECTORS, SCALARS), -1)
        if self.scalar:
            v = torch.zeros_like(v)
        return self.net(torch.cat((v, (s - self.centre) / self.scale), -1))

    def odds(self, row):
        logits = self(row)
        return logits[:, 0] - logits[:, 2]


class SupportedExecution(Execution):
    """Preserve the original execution API, exposing decisions for the latest call.

    Like the parent this is a serial interface. Consume the scores immediately
    after reading. An unreadable page must never inherit the previous decision.
    """

    def __init__(self, execution, systems):
        super().__init__(execution.net, execution.lexicon, capture=False)
        self.systems = dict(systems)
        self.scores = None
        if any(m.training for m in self.systems.values()):
            raise ValueError("Use inference weights only")

    def clear(self):
        self.scores = None

    def _read(self, field):
        self.clear()
        row = observe(self.net, field)
        self.scores = {k: m.odds(row.features) for k, m in self.systems.items()}
        return torch.stack([row.site.float(), row.concentration], 1).flatten()

    def values(self):
        if self.scores is None:
            raise ValueError("No proposal")
        answer = {k: float(v.item()) for k, v in self.scores.items()}
        self.clear()
        return answer
