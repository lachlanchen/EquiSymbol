"""Compare the whole population of visible marks with where the eye looked.

The position model consumes the unmodified optical observations. A much
smaller second head has no access to a spelling or a catalogue. It can
redistribute probability between classes of intervals, never within one.
"""

from __future__ import annotations
from dataclasses import dataclass, asdict
from math import exp, isfinite, log1p, inf
from pathlib import Path
from typing import NamedTuple
import torch
from torch import nn
from torch.nn import functional as F

from . import visual_subject as eye, visual_quotation as output

HAN = eye.HAN
MODES = ("original", "legal", "equal", "product", "singleton", "replace")


def observe(g, delta, ids, valid):
    """Merge before predicting the class, leaving the local spelling private."""
    p = torch.softmax(g.float(), -1)
    groups = torch.stack(
        (
            p[..., : HAN - 2].sum(-1),
            p[..., HAN - 2 : HAN].sum(-1),
            p[..., HAN],
            p[..., HAN + 1],
        ),
        -1,
    )
    step = eye.neighbours(eye.positions(ids, delta.float()), valid)
    return torch.cat((groups, step), -1).masked_fill(~valid.unsqueeze(-1), 0.0)


class Population(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(10, 32)
        self.layers = nn.ModuleList([nn.Conv1d(32, 32, 3, padding=1) for _ in range(2)])
        self.score = nn.Sequential(nn.Linear(68, 32), nn.SiLU(), nn.Linear(32, 1))

    def forward(self, x, valid):
        hidden = ~valid.unsqueeze(-1)
        x = x.masked_fill(hidden, 0.0)
        z = F.silu(self.embed(x)).masked_fill(hidden, 0.0)
        for layer in self.layers:
            d = layer(z.transpose(1, 2)).transpose(1, 2)
            z = (z + F.silu(d)).masked_fill(hidden, 0.0)
        average = z.sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        peak = z.masked_fill(hidden, -torch.inf).amax(1)
        peak = peak.masked_fill(~valid.any(1, keepdim=True), 0.0)
        counts = torch.log1p(x[:, :, :4].sum(1))
        return self.score(torch.cat((average, peak, counts), -1)).squeeze(-1)


def add(x, y):
    if x < y:
        x, y = y, x
    if y == -inf:
        return x
    return x + log1p(exp(y - x))


class Starts(NamedTuple):
    index: int
    high: float
    total: float

    def extend(self, i, value):
        if value > self.high:
            return Starts(i, value, add(self.total, value))
        return self._replace(total=add(self.total, value))


@dataclass(frozen=True)
class Location:
    first: int
    last: int
    high: float
    total: float

    @property
    def ambiguity(self):
        return self.total - self.high

    def add_end(self, starts, end, stop):
        x = starts.high + stop
        total = add(self.total, starts.total + stop)
        if x > self.high:
            return Location(starts.index, end, x, total)
        return Location(self.first, self.last, self.high, total)

    def span(self):
        return tuple(range(self.first, self.last + 1))


@dataclass(frozen=True)
class Scan:
    original: Location
    word: Location | None
    sign: Location | None
    signs: int

    def contrast(self, mode, odds):
        """Positive favours Han. Work in log odds even if raw masses underflow."""
        if self.sign is None or self.word is None:
            return None
        a, b = self.sign, self.word
        if mode == "legal":
            return a.high - b.high
        if mode == "equal":
            return b.ambiguity - a.ambiguity
        if mode == "product":
            return odds + (a.high - b.high)
        if mode == "replace":
            return odds + (b.ambiguity - a.ambiguity)
        raise ValueError(mode)

    def best(self, mode, odds):
        if not isfinite(odds):
            raise ValueError("Class log odds must be finite")
        if mode not in MODES:
            raise ValueError(mode)
        if mode == "original":
            return self.original
        if mode == "singleton":
            return self.sign if self.signs == 1 else self.original
        if self.sign is None:
            return self.word or self.original
        if self.word is None:
            return self.sign
        gap = self.contrast(mode, odds)
        if gap == 0:
            return min((self.word, self.sign), key=lambda v: (v.last, v.first))
        return self.sign if gap > 0 else self.word

    def record(self, odds):
        choices = {k: (r.first, r.last) for k in MODES for r in (self.best(k, odds),)}
        return dict(**asdict(self), odds=odds, choices=choices)


def scan(labels, a, b, h):
    """A single forward scan. The two start sets expire at every non-word site."""
    if not len(a) or not len(a) == len(labels) == len(b) == len(h):
        raise ValueError("Expect aligned, nonempty observations")
    none = Starts(-1, -inf, -inf)
    missing = Location(-1, -1, -inf, -inf)
    all_starts = active = eligible = none
    whole = word = sign = missing
    signs = 0
    prefix = 0.0
    for j, (k, x, y, v) in enumerate(zip(labels, a, b, h, strict=True)):
        if k < 0 or k >= eye.CLASSES or not all(isfinite(z) for z in (x, y, v)):
            raise ValueError("Invalid visual role observation")
        start = float(x) - prefix
        prefix += float(v)
        end = float(y) + prefix
        all_starts = all_starts.extend(j, start)
        whole = whole.add_end(all_starts, j, end)
        if k < HAN:
            active = active.extend(j, start)
            if k < HAN - 2:
                eligible = active
            if eligible.index >= 0:
                word = word.add_end(eligible, j, end)
        else:
            active = eligible = none
            if k == HAN:
                signs += 1
                sign = sign.add_end(Starts(j, start, start), j, end)
    return Scan(
        whole, word if word.first >= 0 else None, sign if signs else None, signs
    )


@torch.inference_mode()
def inspect(model, alphabet, head, image, modes=MODES):
    """Run all specified decisions on precisely the same detected marks."""
    if any(k not in MODES for k in modes):
        raise ValueError("Unknown decision")
    raw, scale = eye.field(image)
    device = next(model.parameters()).device
    features, d = model.see(torch.as_tensor(raw, device=device)[None])
    sites = eye.find_sites(d[0].cpu().numpy())
    if not sites:
        empty = eye.Opening(None, "no_layout", (), (), ())
        return {k: empty for k in modes}, None
    ids = torch.tensor([[i for _, _, i in sites]], device=device)
    mask = torch.ones_like(ids, dtype=torch.bool)
    g, delta, a, b, h = model.read(features, d, ids, mask)
    odds = float(head(observe(g, delta, ids, mask), mask)[0])
    labels = g.argmax(-1)[0].tolist()
    vectors = tuple(x[0].tolist() for x in (a, b, h))
    result = scan(labels, *vectors)
    chosen = {}
    replies = {}
    for k in modes:
        key = result.best(k, odds).span()
        if key not in chosen:
            chosen[key] = eye.resolve(image, sites, labels, key, alphabet, scale)
        replies[k] = chosen[key]
    return replies, dict(**result.record(odds), labels=labels, roles=vectors)


@dataclass
class Reader:
    optics: output.Reader
    head: Population
    mode: str = "replace"

    @classmethod
    def load(cls, optics, weights: Path, sha256: str, mode="replace"):
        if mode not in MODES:
            raise ValueError("Unknown decision")
        return cls(optics, output.restore(weights, sha256, Population()), mode)

    @property
    def selector(self):
        return self.optics.selector

    def locate(self, picture):
        return inspect(
            self.optics.subject, self.optics.alphabet, self.head, picture, (self.mode,)
        )

    def answer(self, book, picture):
        openings, _ = self.locate(picture)
        op = openings[self.mode]
        table = output.table_for(book, op.title)
        if table is None:
            return output.Answer(op, None, output.Decision(), None)
        sheet = output.Sheet.print(table)
        decision = output.find(self.selector, picture, sheet.picture)
        return output.Answer(op, sheet, decision, decision.emit(sheet.channel))
