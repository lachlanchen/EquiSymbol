"""Read a photographed word by marginalising context assignments.

See research/formal/WordBinding.lean and evidence/stream-v1/word-binding.
The axes of contact are (image, role, proposed answer, contextual region).
"""

from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F

from .binding_eyes import SPACE, VISUAL, LIMIT
from .word_vision import DIM

WIDTH = 160
ROLES = 4
KEY = 24
DIST = 16
DROP = 0.15


def partition(activity, contact, *, mean=False, diagnose=False):
    """Integrate all assignments. Empty is the final site, always available."""
    loga = F.pad(activity.float(), (0, 1), value=0.0)
    logp = loga.log_softmax(-1).unsqueeze(-2)
    energy = F.pad(contact.float(), (0, 1), value=0.0)
    out = (logp.exp() * energy).sum(-1) if mean else (logp + energy).logsumexp(-1)
    if diagnose:
        return out.sum(1), (logp + energy).softmax(-1)
    return out.sum(1)


def remove_one(score, occupancy):
    """Unnormalised log weights, deleting each real context site in turn.

    Use the float64 posterior for an audit. Empty is never deleted. The missing
    gauge is constant in the candidate index and cancels from comparisons.
    """
    return score.unsqueeze(-1) + torch.log1p(-occupancy[..., :-1]).sum(1)


def pair_features(loc, codes):
    xy = loc[..., :4]
    # Padded positions, or subpixel differences lost on half storage, stay finite.
    span = (xy[..., 2:] - xy[..., :2]).clamp_min(0.00025)
    ctr = (xy[..., 2:] + xy[..., :2]) * 0.5
    delta = ctr.unsqueeze(2) - ctr.unsqueeze(1)
    den = (span.unsqueeze(2) + span.unsqueeze(1)) * 0.5
    d = delta / den
    aspect = span.log()
    scale = aspect.unsqueeze(2) - aspect.unsqueeze(1)
    vertical = torch.exp(-d.abs())
    dist = d.abs().sum(-1, keepdim=True)
    same = torch.eye(d.size(1), device=d.device).view(1, d.size(1), d.size(1), 1)
    visual = (codes @ codes.transpose(1, 2)).unsqueeze(-1)
    return torch.cat(
        (
            delta * 3,
            d.tanh(),
            d.abs().log1p(),
            vertical,
            scale,
            scale.abs(),
            torch.exp(-0.5 * dist),
            same.expand(d.size(0), -1, -1, -1),
            visual,
            (visual - 0.35).relu() * 4,
        ),
        -1,
    )


class Read(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(WIDTH)
        self.qkv = nn.Linear(WIDTH, 3 * WIDTH)
        self.out = nn.Linear(WIDTH, WIDTH)
        self.ff = nn.Sequential(
            nn.LayerNorm(WIDTH),
            nn.Linear(WIDTH, 2 * WIDTH),
            nn.GELU(),
            nn.Dropout(DROP),
            nn.Linear(2 * WIDTH, WIDTH),
        )
        self.drop = nn.Dropout(DROP)

    def forward(self, h, valid):
        q, k, v = (
            self.qkv(self.norm(h))
            .view(*h.shape[:2], 3, 4, WIDTH // 4)
            .permute(2, 0, 3, 1, 4)
            .unbind()
        )
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        h = h + self.drop(self.out(y.transpose(1, 2).reshape(h.shape)))
        return h + self.drop(self.ff(h))


class Choice(nn.Module):
    """One question, many local proposals and four optional context roles."""

    def __init__(self):
        super().__init__()
        self.metrics = nn.Linear(DIM, WIDTH, bias=False)
        self.marks = nn.Linear(VISUAL - DIM, WIDTH, bias=False)
        self.spatial = nn.Sequential(
            nn.Linear(SPACE, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH)
        )
        self.entry = nn.LayerNorm(WIDTH)
        self.start = nn.Parameter(torch.randn(1, 1, WIDTH) * 0.2)
        self.order = nn.Parameter(torch.randn(1, LIMIT + 1, WIDTH) * 0.12)
        self.read = nn.ModuleList([Read(), Read()])
        self.finish = nn.LayerNorm(WIDTH)
        self.asked = nn.Linear(WIDTH, WIDTH)
        self.attend = nn.Linear(WIDTH, WIDTH)
        self.look = nn.Linear(WIDTH, WIDTH)
        self.value = nn.Linear(WIDTH, WIDTH)
        self.join = nn.Sequential(
            nn.Linear(4 * WIDTH + SPACE + 4, 2 * WIDTH),
            nn.GELU(),
            nn.Dropout(DROP),
            nn.Linear(2 * WIDTH, WIDTH),
            nn.LayerNorm(WIDTH),
        )
        self.base = nn.Sequential(nn.Linear(WIDTH, 64), nn.GELU(), nn.Linear(64, 1))
        self.activities = nn.Linear(WIDTH, ROLES)
        self.endpoint = nn.Linear(WIDTH, ROLES * (2 * KEY + DIST))
        self.drop = nn.Dropout(DROP)
        # Do not initially force occupation on cluttered photographs.
        nn.init.constant_(self.activities.bias, -3.5)
        nn.init.normal_(self.endpoint.weight, std=0.016)
        nn.init.zeros_(self.endpoint.bias)

    def embed(self, table):
        return self.metrics(table[..., :DIM] * math.sqrt(DIM)) + self.marks(
            table[..., DIM:VISUAL] * 4.0
        )

    def question(self, table, length):
        q = self.entry(self.embed(table))
        z = torch.cat((self.start.expand(len(q), -1, -1), q), 1)
        z = self.drop(z + self.order[:, : z.size(1)])
        valid = torch.arange(z.size(1), device=z.device)[None, :] <= length[:, None]
        for block in self.read:
            z = block(z, valid)
        return self.finish(z), valid

    def condition(self, scene, table, length):
        z, valid = self.question(table, length)
        q = self.asked(z[:, :1])
        loc = scene[..., VISUAL:]
        v = self.entry(self.embed(scene) + self.spatial(loc))
        # Cosines between anonymous word pictures, also when a question
        # specifically refers to some other part of the sign.
        a = scene[..., :DIM]
        b = table[..., :DIM]
        sim = a @ b.transpose(1, 2)
        lead = 2.0 * (a[..., :256] @ b[..., :256].transpose(1, 2))
        tail = 2.0 * sim - lead

        def near(x):
            return x.masked_fill(~valid[:, None, 1:], -1.0).amax(-1).clamp_min(0.0)

        peak = near(sim)
        stats = torch.stack(
            (near(lead), near(tail), peak, 4.0 * F.relu(peak - 0.35)), dim=-1
        )
        focus = (self.look(v) @ self.attend(z).transpose(1, 2)) / math.sqrt(WIDTH)
        focus = focus + 6.0 * F.pad(sim, (1, 0), value=0.0)
        match = focus.masked_fill(~valid[:, None, :], -torch.inf).softmax(
            -1
        ) @ self.value(z)
        h = self.join(torch.cat((v, q.expand_as(v), v * q, match, loc, stats), dim=-1))
        return self.drop(h), q[:, 0]

    def factors(self, scene, h, valid):
        base = self.base(h).squeeze(-1).masked_fill(~valid, -torch.inf)
        activity = (
            self.activities(h)
            .transpose(1, 2)
            .masked_fill(~valid[:, None, :], -torch.inf)
        )
        pair = self.endpoint(h).view(*h.shape[:2], ROLES, -1).transpose(1, 2)
        a, b, spatial = pair.split((KEY, KEY, DIST), dim=-1)
        contact = (a @ b.transpose(-2, -1)) / math.sqrt(KEY)
        geo = pair_features(scene[..., VISUAL:], scene[..., :DIM])
        bias = torch.einsum("bijc,bric->brij", geo, spatial) / math.sqrt(DIST)
        energy = 8.0 * torch.tanh((contact + bias) / 8.0)
        return base, activity, energy

    def forward(self, scene, table, n, m, *, mean=False, features=False):
        valid = torch.arange(scene.size(1), device=scene.device)[None, :] < n[:, None]
        h, q = self.condition(scene, table, m)
        base, a, e = self.factors(scene, h, valid)
        score = base + partition(a, e, mean=mean)
        if features:
            return score, base, a, e, h, q
        return score


class Predict(nn.Module):
    """Training only. No candidate features have yet crossed between regions."""

    def __init__(self):
        super().__init__()
        self.pool = nn.Linear(WIDTH, WIDTH)
        self.project = nn.Sequential(
            nn.Linear(2 * WIDTH, 2 * WIDTH),
            nn.GELU(),
            nn.LayerNorm(2 * WIDTH),
            nn.Linear(2 * WIDTH, DIM),
        )

    def forward(self, activity, h, q, visible):
        weights = activity.masked_fill(~visible[:, None, :], -torch.inf)
        mass = F.pad(weights, (0, 1), value=0.0).softmax(-1)[..., :-1]
        v = self.pool(h).reshape(*h.shape[:2], ROLES, -1).transpose(1, 2)
        context = (mass.unsqueeze(-1) * v).sum(2).flatten(1)
        return F.normalize(self.project(torch.cat((q, context), -1)), dim=-1)


class Learner(nn.Module):
    def __init__(self):
        super().__init__()
        self.choice = Choice()
        self.predict = Predict()

    def forward(self, scene, words, n, m, index, best, visible, target, mode):
        if mode == "blind":
            m = torch.zeros_like(m)
        score, _, a, _, h, q = self.choice(
            scene, words, n, m, mean=mode == "mean", features=True
        )
        weight = 0.15 + 0.85 * (2 * best).clamp(max=1.0)
        loss = (F.cross_entropy(score, index, reduction="none") * weight).mean()
        hidden = self.predict(a, h, q, visible)
        if mode == "shuffle":
            target = target.roll(1, 0)
        contrastive = hidden @ F.normalize(target, dim=-1).T / 0.08
        pred_loss = F.cross_entropy(
            contrastive, torch.arange(len(target), device=target.device)
        )
        full = loss if mode in ("selection", "blind") else loss + 0.3 * pred_loss
        with torch.no_grad():
            stats = torch.stack(
                (full, loss, pred_loss, (score.argmax(1) == index).float().mean())
            )
        return full, stats
