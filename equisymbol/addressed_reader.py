"""One likelihood over pictured citations, computed results and refusal.

The Page and Address readers have identical trainable state. A location is
an owned physical start. It remains distinct from a normalized calculation.
"""

from typing import NamedTuple
import torch
from torch.nn import functional as F
from . import numerical_vision as operators
from . import window_reader
from .numerical_vision import MASK, PAIR, Reading, Scene, normalized, gather
from .phrase_reader import INTERVAL, Field


class Forecast(NamedTuple):
    positive: Reading
    log_odds: torch.Tensor
    script: torch.Tensor


def tilt(law, weight):
    """Normalize a supported branch. Never add support to an empty one."""
    support = law > MASK * 0.5
    raw = (law + weight).masked_fill(~support, MASK)
    log_z = raw.logsumexp(-1).masked_fill(~support.any(-1), 0.0)
    return (raw - log_z[:, None]).masked_fill(~support, MASK), log_z


def attach(prior, scene, strength, owned, *, addressed):
    """Return the positive conditional distribution and positive vs null odds."""
    valid = scene.page >= 0
    index = scene.page.clamp_min(0)
    e = strength[index].masked_fill(~valid, 0.0)
    n = owned[index].float().masked_fill(~valid, 0.0)
    # One copy per eligible start. Invalid views stay out of the partition.
    log_size = n.clamp_min(1).log()
    common = (e + log_size).masked_fill(~valid, MASK).logsumexp(1) - n.sum(1).log()
    if not addressed:
        return prior, common

    # Every mark of a particular interval or operand belongs to a single
    # action, including when the mark itself appears in overlapping windows.
    eye = e.gather(1, scene.view.clamp_min(0))
    joint = ((eye[:, :, None] + eye[:, None, :]) * 0.5).flatten(1)
    loc, loc_z = tilt(prior.log_view, e)
    read, read_z = tilt(prior.log_address, eye)
    rest, rest_z = tilt(prior.log_complement, eye)
    add, add_z = tilt(prior.log_total, joint)
    diff, diff_z = tilt(prior.log_gap, joint)
    correction = torch.stack([loc_z, common, read_z, rest_z, add_z, diff_z], 1)
    kinds, total = tilt(prior.log_kind, correction)
    return Reading(
        kinds, loc, prior.log_quote, prior.log_literal, read, rest, add, diff
    ), total


class Reader(operators.Reader):
    def __init__(self, base, *, addressed):
        super().__init__(base, order=False)
        self.decision = window_reader.Reader(base).decision
        self.addressed = bool(addressed)

    # Same physical features, ownership and action scores as the immutable
    # operators.Reader. Expose the shared summary before either use.
    def forward(self, field: Field, bounds, scene: Scene):
        body = self.base
        ix, valid, glyph = body.features(field)
        x = body.context(field, ix, glyph, 0)
        score = body.pick(field, x, glyph, ix, valid)
        u = torch.arange(ix.size(1), device=x.device)[None, :]
        j = u - field.sizes[:, :1]
        legal = (j >= bounds[:, :1]) & (j < bounds[:, 1:])
        raw = (
            score.float()
            .unflatten(1, (-1, INTERVAL))
            .masked_fill(~legal[..., None], MASK)
        )
        quote = F.log_softmax(raw.flatten(1), -1)

        # Each window contributes a question summary and its strongest extract.
        best = quote.detach().argmax(1, keepdim=True) // INTERVAL
        suggestion = gather(
            x.flatten(0, 1),
            ix.gather(1, best)[:, 0]
            + torch.arange(len(ix), device=x.device) * x.size(1),
        )
        w = torch.zeros(x.shape[:2], device=x.device, dtype=torch.float32)
        w.scatter_add_(1, ix, (j < 0).float())
        prompt = (x * (w / field.sizes[:, :1])[..., None]).sum(1)
        summary = torch.cat([x[:, 0], prompt, suggestion], -1)
        local = self.decision(summary).float()
        overview = self.viewpoint(summary)
        member, view, left, right, rank, percent = scene
        b, nw = member.shape
        n = view.size(1)
        wh = gather(overview, member.clamp_min(0)) + self.turn.weight[:nw]
        ok = view >= 0
        show = member.gather(1, view.clamp_min(0)).clamp_min(0)

        def locate(offset):
            k = show * ix.size(1) + offset
            visual = gather(glyph.flatten(0, 1), k)
            group = ix.flatten().index_select(0, k.flatten()).reshape_as(k)
            semantic = gather(x.flatten(0, 1), show * x.size(1) + group)
            return torch.cat([semantic, visual], -1)

        places = self.combine(torch.cat([locate(left), locate(right)], -1))
        rank = rank if self.order else torch.zeros_like(rank)
        places = places + self.spot.weight[:n] + self.coordinate(rank)
        all_views = member >= 0
        start = self.focus.expand(b, -1, -1)
        evidence = self.pre(torch.cat((start, wh, places), 1))
        keep = torch.cat([torch.ones_like(all_views[:, :1]), all_views, ok], 1)
        for layer in self.read:
            evidence = layer(evidence, keep[:, None, None, :])
        page, views, eyes = self.drop(evidence).split([1, nw, n], dim=1)
        page = page.squeeze(1)
        log_view = normalized(self.location(views).squeeze(-1), all_views)

        # The pair energies are symmetric even though each legal action is
        # represented only in the strict upper triangle.
        scalar = self.point(eyes).float()
        one, rest, add, diff = scalar.unbind(-1)
        terms = self.address(eyes).view(b, n, 2, 2, PAIR).permute(2, 3, 0, 1, 4)
        a, z = terms.unbind(1)
        link = (a @ z.transpose(-1, -2)).float()
        link = (link + link.transpose(-1, -2)) * (0.5 / PAIR**0.5)
        pair = (ok[:, :, None] & ok[:, None, :]).triu(1).flatten(1)

        def pairs(score, h):
            logits = h + score[:, :, None] + score[:, None, :]
            return normalized(logits.flatten(1), pair)

        complement = percent & ok
        two = pair.any(1)
        always = all_views[:, 0]
        branches = torch.stack(
            [always, always, ok.any(1), complement.any(1), two, two], 1
        )
        prior = Reading(
            normalized(self.operation(page), branches),
            log_view,
            quote,
            F.log_softmax(self.count(page).float(), -1),
            normalized(one, ok),
            normalized(rest, complement),
            pairs(add, link[0]),
            pairs(diff, link[1]),
        )
        yes, odds = attach(
            prior,
            scene,
            local[:, 0],
            bounds[:, 1] - bounds[:, 0],
            addressed=self.addressed,
        )
        return Forecast(yes, odds, local[member[:, 0], 1:])


def objective(forecast, scene, targets, amounts, labels, absent, language):
    """Log loss of an approved response set, plus the auxiliary script loss."""
    r, odds, script = forecast
    conditional = operators.objective(r, scene, targets, amounts, labels)
    refusal = F.softplus(odds)
    acceptance = F.softplus(-odds) + conditional
    auxiliary = F.cross_entropy(script, language, reduction="none")
    return torch.where(absent, refusal, acceptance) + 0.1 * auxiliary
