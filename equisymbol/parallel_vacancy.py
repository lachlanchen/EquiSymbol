"""Decision on one visual occupancy, learned from parallel questions."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from . import unbound_ink as legacy

ARMS = ("natural", "parallel", "matched")
N = 3 * 4 * 1024
OPTICS = 3 * 384
WIDTH = N + OPTICS + 6
W = legacy.cuts.W


def filters(field, best):
    # B x 3 x T. Empty rest-of-page gets a zero vector, never an invalid mean.
    i = torch.arange(field.marks.size(1), device=field.marks.device)
    j = (best // W)[:, None]
    z = (best % W)[:, None] + 1
    q = i < field.sizes[:, :1]
    live = i < field.sizes.sum(1, keepdim=True)
    focus = (i >= j) & (i < j + z)
    m = torch.stack([q, focus, live & ~q & ~focus], 1).float()
    return m / m.sum(-1, keepdim=True).clamp_min(1.0)


def describe(field, best, g, layers, measurements):
    """Gather by *marks*. Dividing by runs would reweight long words."""
    masks = filters(field, best)
    owners = g.owner[:, None, :].expand_as(masks)
    counts = masks.new_zeros((len(masks), 3, field.words.size(1)))
    counts.scatter_add_(2, owners, masks)
    fields = []
    for h in layers:
        state = h.float()
        fields.append(torch.cat((state[:, :1], counts.bmm(state)), dim=1).flatten(1))
    fields.append(masks.bmm(field.optics.float()).flatten(1))
    x = torch.cat(fields, dim=1).bfloat16().float()
    return torch.cat((x, measurements.float().clamp(-32, 32) / 8), dim=1)


def observe(net, field):
    if net.law != 0:
        raise ValueError("Conserve weights required")
    with torch.autocast("cuda", enabled=False):
        reading = net.prior(field.words)
        g = legacy.cuts.bands(field)
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=field.words.is_cuda):
        with legacy.strict.scores():
            a, b = net.refine.terms(field, g, reading)
            y, _ = legacy.cuts.lift(a, b, g)
    best, values = legacy.compare(reading.raw, a, y, g)
    with torch.autocast("cuda", enabled=False), legacy.strict.scores():
        features = describe(field, best, g, reading.state, values)
    return best, values, features


class Evidence(nn.Module):
    """Predict P(supported) and P(location correct | supported)."""

    def __init__(self):
        super().__init__()

        def projection(i, k):
            return nn.Sequential(nn.LayerNorm(i), nn.Linear(i, k), nn.GELU())

        self.depth = nn.ModuleList(projection(1024, 160) for _ in range(3))
        self.optical = projection(384, 64)
        width = 3 * 6 * 160 + 3 * 64 + 6
        self.predict = nn.Sequential(
            nn.Dropout(0.15),
            nn.Linear(width, 384),
            nn.LayerNorm(384),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(384, 2),
        )

    def forward(self, x):
        taps, cells, base = x.split([N, OPTICS, 6], dim=1)
        sections = []
        for p, layer in zip(
            taps.reshape(-1, 3, 4, 1024).unbind(1), self.depth, strict=True
        ):
            h = layer(p)
            q, e = h[:, 1], h[:, 2]
            sections.extend((h.flatten(1), q * e, (q - e).abs()))
        sections.extend((self.optical(cells.reshape(-1, 3, 384)).flatten(1), base))
        return self.predict(torch.cat(sections, dim=1))


def hit_odds(z):
    support, hit = z.unbind(-1)
    return support - F.softplus(-hit)


def event_logs(z):
    support, hit = z.unbind(-1)
    prob = F.logsigmoid(support)
    return torch.stack(
        (prob + F.logsigmoid(hit), prob + F.logsigmoid(-hit), F.logsigmoid(-support)),
        dim=-1,
    )


def conditional(z):
    """Input ordered (+ English, - English, + Chinese, - Chinese)."""
    p, m, q, n = z.unbind(-1)
    d, e = p - m, q - n
    return (
        F.softplus(-d)
        + F.softplus(-e)
        + 2 * (torch.sigmoid(d) - torch.sigmoid(e)).square()
    )


def loss(z, y, w, paired):
    values = -event_logs(z).gather(1, y[:, None]).squeeze(1)
    score = (w * values).mean()
    if not paired:
        return score
    if len(y) % 4:
        raise ValueError("Incomplete bilingual group")
    return score + conditional(z[:, 0].reshape(-1, 4)).sum() / len(y)
