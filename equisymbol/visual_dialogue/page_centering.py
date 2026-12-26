"""A volume offset per visual question style.

A query sees only the calibrated index. A book can be processed before a
single query is available. All comparisons after the patch lookup are on
integers, and the witness belongs to the actual winner after subtraction.
"""

from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors.torch import load, save

from . import page_search as p

MODEL = Path("models/glyph-stream/page-centering")
STYLES = 3
WORDS = 128
WIDTH = p.GROUPS * p.N


def scores(raw, background, width, weight, quarter):
    """Common denominator 4·width·weight·2^24, with arbitrary Python integers."""
    if (
        len(raw) != len(background)
        or not len(raw)
        or not 0 <= quarter <= 8
        or width <= 0
        or weight <= 0
        or any(
            not isinstance(i, int) or isinstance(i, bool)
            for i in (*raw, *background, width, weight, quarter)
        )
    ):
        raise ValueError("Incompatible page offsets")
    return tuple(
        4 * weight * x - quarter * width * b
        for x, b in zip(raw, background, strict=True)
    )


def winner(row):
    return max(range(len(row)), key=row.__getitem__)


def guard(reduced, reference):
    """Record per-book offset errors on the same unit as the score.

    A uniform error plus an arbitrary constant may be much larger than
    the oscillation. Only the latter matters to differences.
    """
    if not reduced or len(reduced) != len(reference):
        raise ValueError("Compare the same book")
    i = winner(reduced)
    error = [x - y for x, y in zip(reduced, reference, strict=True)]
    spread = max(error) - min(error)
    gap = (
        None
        if len(reduced) == 1
        else reduced[i] - max(x for j, x in enumerate(reduced) if j != i)
    )
    return dict(
        page=i, spread=spread, margin=gap, certified=gap is None or gap > spread
    )


def offset(patches, weight, pages):
    """One background total per page. The vectors are pooled at indexing."""
    if (
        not pages
        or len(patches) != len(weight)
        or weight.dtype != torch.int64
        or weight.ndim != 1
        or int(weight.sum()) > 1 << 20
        or torch.any(weight <= 0)
        or len(patches) < 1
        or min(map(len, pages)) <= 0
        or max(map(len, pages)) > 4096
    ):
        raise ValueError("Invalid patch masses or pages")
    out = []
    start = 0
    while start < len(pages):
        end = start
        width = 0
        while end < len(pages) and width + len(pages[end]) <= 4096:
            width += len(pages[end])
            end += 1
        group = pages[start:end]
        panel = torch.cat(group)
        lengths = list(map(len, group))
        total = torch.zeros(len(group), dtype=torch.int64, device=panel.device)
        for x, w in zip(patches.split(128), weight.split(128), strict=True):
            v = p.lookup(x, panel)
            best = torch.stack([z.amax(dim=1) for z in v.split(lengths, dim=1)])
            total += (best * w[None, :]).sum(dim=1)
        out.append(total)
        start = end
    return tuple(torch.cat(out).tolist())


@dataclass(frozen=True)
class Selection:
    raw: p.Rank
    adjusted: p.Rank
    style: int
    quarter: int
    denominator: int


class Center:
    def __init__(self, mu, banks, quarters):
        self.mu = mu.cpu().double().flatten(1)
        if (
            tuple(mu.shape) != (STYLES, p.GROUPS, p.N)
            or len(banks) != STYLES
            or len(quarters) != STYLES
        ):
            raise ValueError("Need three visual styles")
        self.banks = tuple(banks)
        self.quarters = tuple(quarters)
        self.mass = tuple(int(w.sum()) for _, w in self.banks)
        for x in [mu] + [x for x, _ in banks]:
            if (
                x.ndim != 3
                or x.shape[1:] != (p.GROUPS, p.N)
                or x.dtype != torch.float32
                or not x.isfinite().all()
                or (x < 0).any()
                or (x > 1).any()
                or (x.sum(-1) - 1).abs().max() > 2e-6
            ):
                raise ValueError("Invalid reference probabilities")
        for (x, w), a in zip(banks, quarters, strict=True):
            if (
                len(x) > WORDS
                or not len(x)
                or tuple(w.shape) != (len(x),)
                or w.dtype != torch.int64
                or int(w.min()) < 8
                or int(w.max()) > 1 << 18
                or int(w.sum()) > 1 << 20
                or not isinstance(a, int)
                or isinstance(a, bool)
                or not 0 <= a <= 8
            ):
                raise ValueError("Damaged background bank")

    def style(self, query):
        if query.ndim != 3 or query.shape[1:] != (p.GROUPS, p.N) or not len(query):
            raise ValueError("A question is a nonempty sequence of soft patch codes")
        z = query.flatten(1).cpu().double().mean(0)
        if not z.isfinite().all():
            raise ValueError("Non-finite question")
        return int((self.mu - z).square().sum(1).argmin())

    def index(self, pages):
        return tuple(offset(x, w, pages) for x, w in self.banks)

    def select(self, q, pages, offsets):
        if len(offsets) != STYLES or any(len(r) != len(pages) for r in offsets):
            raise ValueError("Background for a different number of pages")
        raw = p.solve(q, pages)
        j = self.style(q)
        a = self.quarters[j]
        v = scores(raw.scores, offsets[j], len(q), self.mass[j], a)
        selected = winner(v)
        if raw.winner == selected:
            path = raw.path
        else:
            # The offset never changes the best patch on a fixed page.
            proof = p.solve(q, [pages[selected]])
            if proof.scores != (raw.scores[selected],):
                raise ArithmeticError("Inconsistent raw page score")
            path = proof.path
        return Selection(
            raw, p.Rank(v, path), j, a, 4 * len(q) * self.mass[j] * p.SCALE
        )

    def dump(self):
        row = {
            "style": self.mu.float().reshape(STYLES, p.GROUPS, p.N),
            "quarter": torch.tensor(self.quarters, dtype=torch.int64),
        }
        for i, (x, w) in enumerate(self.banks):
            row["bank" + str(i)] = x.cpu().contiguous()
            row["mass" + str(i)] = w.cpu().contiguous()
        return save(row)

    @classmethod
    def restore(cls, raw, device):
        data = load(raw)
        mu = data.pop("style")
        quarters = data.pop("quarter")
        banks = [
            (data.pop("bank" + str(i)).to(device), data.pop("mass" + str(i)).to(device))
            for i in range(STYLES)
        ]
        if data or quarters.dtype != torch.int64 or quarters.shape != (STYLES,):
            raise ValueError("Damaged centering model")
        return cls(mu, banks, quarters.tolist())
