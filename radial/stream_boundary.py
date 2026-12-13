"""Optical title boundaries. An optional second decision can consult a local index."""

from __future__ import annotations

import json
from pathlib import Path
from dataclasses import dataclass

import torch

from .stream_illustrated_writer import HERE, file_hash
from .stream_spot import Locator, Span, LIMIT, features
from .stream_indication import consult

STUDY = "stream-v1/illustrated/boundaries"


def restore(pin, *, device="cpu", root=HERE):
    path = Path(root)
    card = path / "evidence" / STUDY / "ink.json"
    if not pin or file_hash(card) != pin:
        raise ValueError("Unexpected visual boundary checkpoint")
    x = json.loads(card.read_bytes())
    items = x["epochs"]
    if x["mode"] != "ink" or x["params"] != 82882 or [r["epoch"] for r in items] != [1, 2, 3, 4]:
        raise ValueError("Unexpected architecture or epochs")
    best = min(items, key=lambda v: v["validation"]["nats"])
    i = best["epoch"]
    if i != x["selected"] or x["nats"] != best["validation"]["nats"] or x["weight"] != best["weight"]:
        raise ValueError("Different selected weights")
    return Locator.load(
        path / ".local" / STUDY / "ink" / f"epoch{i}.safetensors", x["weight"], "ink", device
    )


@torch.inference_mode()
def proposals(model, question):
    """First 32 spans of one typed question. Preserve raw scores and row-major ties."""
    n = len(question)
    if not 0 < n <= LIMIT:
        raise ValueError("Invalid question length")
    shape = features(question.cells, model.mode).to(model.device)
    size = torch.tensor([n], device=model.device)
    scores = model.net(shape[None], size, size)[0].flatten()
    mass = scores.softmax(dim=0)
    if not torch.isfinite(mass).all():
        raise ValueError("Invalid boundary probabilities")
    valid = scores.isfinite().nonzero().flatten()
    idx = valid[torch.argsort(scores[valid], descending=True, stable=True)[:33]]
    keys, values, raw = idx.tolist(), mass[idx].tolist(), scores[idx].tolist()
    spans = []
    for r, flat in enumerate(keys[:32]):
        i, j = divmod(flat, n)
        cells = question.take(range(i, j + 1))
        spans.append(
            (
                Span(
                    "question", i, j + 1, cells, values[r], values[r + 1] if r + 1 < len(values) else 0.0
                ),
                raw[r],
            )
        )
    return spans


@dataclass(frozen=True)
class Fixed:
    span: Span
    mode: str

    def select(self, question, subject=None):
        s = self.span
        if (
            subject is not None
            or question.take(range(s.begin, s.end)).fingerprint != s.chosen.fingerprint
        ):
            raise ValueError("Proposal does not address this visual request")
        return s


def compare(agent, model, request):
    """One image result or two typed visits. No external titles are accepted."""
    with agent.guard:
        if request.question is not None:
            raw = consult(agent, model, request)
            return raw, raw, dict(proposals=[], chosen=0, tried=0)
        request.query.verify()
        candidates = proposals(model, request.query.folio)
        trail = dict(proposals=[dict(**s.receipt(), score=v) for s, v in candidates], chosen=0, tried=0)
        for k, (span, _) in enumerate(candidates):
            visit = consult(agent, Fixed(span, model.mode), request)
            trail["tried"] += 1
            if k == 0:
                raw = visit
            if visit.page is not None:
                trail["chosen"] = k
                return raw, visit, trail
        return raw, raw, trail
