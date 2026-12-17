"""Read a long glyph stream with one learned distribution over local fields.

All intervals refer to *positions* on the original page. Duplicated addresses
are counted once even if they have two different scores. A window has no
access to the reference or its absolute position through the feature vector.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from math import log

import numpy as np
import torch

from .extended_reading import Extended, Optics, Readings, _field
from .field_system import _quotation
from .overlap_law import LIMIT, METHODS, SEAM, SHARED, SPAN, _logits, _weight, reconcile, windows
from .visual_runs import expected
from .visual_support import WIDTH, features

RULES = (*METHODS, "zero", "learned")


def addresses(n: int):
    """Number of nonempty intervals of at most SPAN marks in n positions."""
    k = min(n, SPAN)
    return k * (2 * n - k + 1) // 2


@lru_cache(2048)
def geometry(cuts):
    """Sum reciprocal multiplicities separately for each local field."""
    weights = np.asarray([addresses(j - i) for i, j in cuts], np.float64)
    half = addresses(SEAM) / 2
    for k, ((a, b), (c, d)) in enumerate(zip(cuts, cuts[1:])):
        if b - c != SEAM or b - a < 2 * SEAM or d - c < 2 * SEAM:
            raise ValueError("Expected pairwise intersections without triple coverage")
        weights[k : k + 2] -= half
    if cuts[0][0] != 0 or sum(weights) != addresses(cuts[-1][1]) or np.any(weights <= 0):
        raise ValueError("Incomplete, duplicate or missing interval")
    weights.setflags(write=False)
    return weights


def target(cuts, regions):
    """Only for training. Spread equal mass over unique accepted physical regions."""
    unique = sorted(set(tuple(r) for r in regions))
    if not unique:
        raise ValueError("Empty answer set")
    t = np.zeros(len(cuts), dtype=np.float64)
    for a, b in unique:
        seen = [k for k, (i, j) in enumerate(cuts) if i <= a < b <= j]
        if not 1 <= len(seen) <= 2 or b - a > SPAN:
            raise ValueError("Unrepresentable target")
        t[seen] += 1 / (len(seen) * len(unique))
    return t


def gains(data, vector):
    v = np.asarray(vector, np.float64)
    x = np.asarray(data, np.float64)
    if v.shape != (WIDTH,) or x.ndim != 2 or x.shape[1] != WIDTH:
        raise ValueError("Need one scale vector and one feature row per window")
    z = x @ v
    if not np.isfinite(z).all():
        raise ArithmeticError("Nonfinite scale")
    return z


def scales(arrays, cuts):
    """Normalize each local field after dividing by address multiplicity."""
    for k, (scores, (i, j)) in enumerate(zip(arrays, cuts, strict=True)):
        x = _logits(scores, j - i)
        x -= x.max()
        if k:
            x[:SEAM][SHARED] -= log(2)
        if k + 1 < len(cuts):
            x[-SEAM:][SHARED] -= log(2)
        yield x - _weight(x)


def project(arrays, data, dimension, q, vector, methods=RULES):
    """All six laws are computed from the very same local scores."""
    from .overlap_law import Projection

    if not methods or set(methods) - set(RULES):
        raise ValueError("Unsupported whole-page measure")
    cuts = windows(dimension, q)
    legacy = tuple(m for m in methods if m in METHODS)
    out = reconcile(arrays, dimension, q, methods=legacy) if legacy else Projection(cuts, (), (), {})
    gate = {}
    for m in ("zero", "learned"):
        if m in methods:
            logg = np.log(geometry(cuts))
            if m == "learned":
                gain = gains(data, vector)
                if gain.shape != logg.shape:
                    raise ValueError("Wrong number of windows")
                logg += gain
            gate[m] = logg - _weight(logg)
            out.fields[m] = np.full((dimension, SPAN), -np.inf)
    if gate:
        for k, ((i, j), z) in enumerate(zip(cuts, scales(arrays, cuts), strict=True)):
            for m, logg in gate.items():
                portion = out.fields[m][i:j]
                np.logaddexp(portion, z + logg[k], out=portion)
    return out, gate


@torch.inference_mode()
def observe(net, field):
    if net.training or len(net.extra):
        raise ValueError("Freeze the original visual reader")
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=field.words.is_cuda):
        owner, active, cells = net.features(field)
        x = net.context(field, owner, cells, 0)
        score = net.pick(field, x, cells, owner, active)
    return score, features(field, owner, x, score).features


@dataclass(frozen=True)
class Articles(Readings):
    data: dict

    def join(self, vector, *, erase=False, methods=RULES):
        return project(self.scores[erase], self.data[erase], len(self.page), self.q, vector, methods)


class Article(Extended):
    @torch.inference_mode()
    def score(self, question, *, erase=(False,)):
        reader = self.reader
        execution = reader.attention
        prompt = reader.model.prepare(question).working.visual
        n, q = len(self.page), len(prompt)
        cuts = windows(n, q)
        head = Optics.measure(reader, prompt.cells, self.names.copy())
        scores = {e: [] for e in erase}
        data = {e: [] for e in erase}
        for i, j in cuts:
            keys = np.concatenate((head.keys, self.ink.keys[i:j]))
            row = torch.cat((head.rows, self.ink.rows[i:j]))
            matches = (head.identities[:, None] == self.ink.identities[None, i:j]).astype("f4")
            detail = expected(head.identities, matches)
            for e in sorted(scores):
                if e:
                    keys[:q] = 0
                    row[:q].zero_()
                    detail[:, 8:] = 0
                field = _field(execution, keys, row, detail, q)
                logits, one = observe(execution.net, field)
                scores[e].append(logits.reshape(-1, SPAN)[q:].float().cpu().numpy())
                data[e].append(one[0].float().cpu().numpy())
        return Articles(self.page, q, scores, {e: np.stack(z) for e, z in data.items()})


@torch.inference_mode()
def ask(page, question, vector):
    """Short prompts take the original unmodified path."""
    prompt = page.model.model.prepare(question).working.visual
    if len(prompt) + len(page) <= LIMIT:
        return page.ask(question)
    reading = Article(page).score(prompt)
    joined, g = reading.join(vector, methods=("learned",))
    data = _quotation(reading.report(joined, "learned"))
    return dict(
        data,
        method="learned",
        windows=[list(r) for r in joined.cuts],
        probabilities=np.exp(g["learned"]).tolist(),
    )
