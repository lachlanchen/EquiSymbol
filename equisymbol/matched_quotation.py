"""Matched support for a short quotation. The image supplies every answer mark."""

from __future__ import annotations

from copy import copy
import math
from pathlib import Path

import torch
from safetensors.torch import load_file

from . import parallel_vacancy as m, unbound_ink as prior
from . import read_interval as base

ARMS = m.ARMS
ACTIVE = ("matched",)
EXTRA = ("transport", "zero_owner", "every")
METHODS = (
    tuple(q for arm in ARMS for q in (arm, "cal_" + arm, "support_" + arm)) + EXTRA
)
strict = prior.strict
v = prior.v


def decisions(group, scores, limits):
    arms = tuple(k for k in ARMS if k in scores)
    if (
        group not in (0, 1)
        or arms not in (ARMS, ACTIVE)
        or not all(map(math.isfinite, scores.values()))
    ):
        raise ValueError("Missing field or group")
    if set(scores) != (
        set(prior.COMPONENTS) | {s for k in arms for s in (k, "p_" + k)}
    ):
        raise ValueError("Incomplete evidence")
    choices = {
        "every": True,
        "transport": v.allow(scores["transport"], limits["transport"][group]),
        "zero_owner": v.allow(scores["owner"], 0.0),
    }
    for arm in arms:
        choices[arm] = v.allow(scores[arm], 0.0)
        choices["support_" + arm] = v.allow(scores["p_" + arm], 0.0)
        choices["cal_" + arm] = v.allow(scores[arm], limits[arm][group])
    return choices


class MatchedExecution(prior.PresenceExecution):
    def __init__(self, net, lexicon, heads, *, capture=False):
        self.heads = heads
        if tuple(heads) not in (ARMS, ACTIVE) or any(
            h.training or any(p.requires_grad for p in h.parameters())
            for h in heads.values()
        ):
            raise ValueError("Frozen evidence heads required")
        self.fields = prior.COMPONENTS + tuple(s for k in heads for s in (k, "p_" + k))
        super().__init__(net, lexicon, capture=capture)

    def _read(self, field):
        best, raw, features = m.observe(self.net, field)
        extra = []
        for h in self.heads.values():
            value = h(features)
            extra.extend((m.hit_odds(value), value[:, 0]))
        self.eager = torch.cat((raw, torch.stack(extra, dim=1)), dim=1)
        return torch.stack([best.float(), raw[:, -1].exp()], 1).flatten()

    @torch.inference_mode()
    def __call__(self, *args):
        self.latest = None
        result = prior.Execution.__call__(self, *args)
        matrix = (
            self.saved[prior.layout(*self.last_layout)] if self.buffers else self.eager
        )
        self.latest = dict(zip(self.fields, matrix[0].tolist(), strict=True))
        return result


def decide(view, attention, group, limits):
    proposal = view.answer(attention)
    scores = attention.take()
    choices = decisions(group, scores, limits)
    verdict = prior.Verdict(proposal, choices["matched"], scores["matched"], 0.0)
    return prior.Decision(group, scores, choices, verdict)


def restore_heads(manifest, folder, device, compare):
    if not manifest["complete"] or set(manifest["models"]) != set(ARMS):
        raise ValueError("Incomplete training")
    heads = {}
    for arm in ARMS if compare else ACTIVE:
        weight = base.reader.base.verified(
            Path(folder) / (arm + ".safetensors"), manifest["models"][arm]["weights"]
        )
        head = m.Evidence()
        head.load_state_dict(load_file(str(weight), device="cpu"), strict=True)
        heads[arm] = head.to(device).eval().requires_grad_(False)
        assert sum(p.numel() for p in head.parameters()) == manifest["learnable"]
    return heads


class Reader(prior.Reader):
    def __init__(self, model, profile, heads, limits, *, capture=False):
        old = model.attention
        if old.net.law != 0 or old.buffers or not model.sparse:
            raise ValueError("Restore an unbuffered Conserve reader")
        self.net = copy(model)
        self.rule = profile
        self.limits = limits
        self.net.attention = MatchedExecution(
            old.net, old.lexicon, heads, capture=capture
        )
        self.net.aux_bytes += self.net.attention.bytes - old.bytes
        self.index = {prior.identity(g): v.key(g) for g in model.register}

    def size(self):
        base = self.net.inventory()
        extra = [p for h in self.net.attention.heads.values() for p in h.parameters()]
        n = sum(p.numel() for p in extra)
        return dict(
            total=base["total"] + n,
            base=base,
            added=n,
            extra_bytes=sum(p.numel() * p.element_size() for p in extra),
        )

    @torch.inference_mode()
    def read(self, question, source):
        photo = isinstance(source, prior.Image.Image) or (
            isinstance(source, bytes) and not source.startswith((b"<", b"eqglyph\x01"))
        )
        value = prior._frame_or_image(source) if photo else source
        if photo and not isinstance(value, prior.Folio):
            view, group = self.observe(question, value)
        else:
            view = self.net.separated(question, value)
            group = self.rule.assign(view.question)
        return decide(view, self.net.attention, group, self.limits)
