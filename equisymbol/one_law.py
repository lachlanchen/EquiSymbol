"""A one-picture answer is a surface, not a privileged action.

This module works on anonymous RGBA cells and already normalized natural
log probabilities. The executable search never needs a list of expected
answers. It accepts controls as *distinct visible events*. Consequently a
lookup, even one that eventually produces ink, is outside a one-cell reply.
"""

from __future__ import annotations
from dataclasses import dataclass, field
from math import exp, expm1, inf, isfinite, log
from typing import Callable

import numpy as np
from radial.stream_folio import Glyph

NIL = -inf
MARGIN = 1e-6


def key(cell: Glyph):
    return cell.width, cell.height, cell.rgba


def paper(cell: Glyph):
    """Invert a physical 16-square native stamp, or return None."""
    if (cell.width, cell.height) != (16, 16):
        return None
    r = cell.rgba
    gray = r[::4]
    if r[3::4] != b"\xff" * 256 or gray != r[1::4] or gray != r[2::4]:
        return None
    return gray.translate(_NEGATIVE)


_NEGATIVE = bytes(reversed(range(256)))


def square(raw):
    rgba = bytearray(b"\xff" * 1024)
    gray = raw.translate(_NEGATIVE)
    for i in range(3):
        rgba[i::4] = gray
    return Glyph(16, 16, bytes(rgba)).anonymous()


def _logdiff(p, s):
    if s > p + 1e-10:
        raise ArithmeticError("Stopped paths exceed their first-cell marginal")
    if s >= p:
        return NIL
    return p + log(-expm1(s - p))


def _vector(a, n):
    x = np.asarray(a, dtype=np.float64)
    if x.shape != (n,) or not np.isfinite(x).all() or (x > 1e-11).any():
        raise ArithmeticError("Expected a finite vector of log probabilities")
    return x


@dataclass(frozen=True, slots=True)
class Route:
    """Indices in the marked page (including roles) or in the drawing bank."""

    origin: str
    index: int


@dataclass(frozen=True, slots=True)
class Candidate:
    image: Glyph = field(repr=False)
    route: Route
    logp: float
    routes: int

    @property
    def mass(self):
        return exp(self.logp)


@dataclass(frozen=True, slots=True)
class Decision:
    """Every candidate's score is for its own comparison, without conditioning.

    For 'completed' this is the actual joint mass of one cell and immediate
    termination. 'completed' is None on abstention. The 'leading' result is
    then provisional and must not silently replace it.
    """

    individual: Candidate
    single: Candidate
    prefix: Candidate
    leading: Candidate
    completed: Candidate | None
    singleton_rival: float
    unrestricted_rival: float
    unrestricted: bool
    inspected: int
    tested_routes: int
    outcomes: int
    aliases: int
    cross_kind: int

    @property
    def answer(self):
        return self.completed.image if self.completed is not None else None


class Bank:
    def __init__(self, drawings):
        self.tiles = tuple(bytes(x) for x in drawings)
        self.index = {x: i for i, x in enumerate(self.tiles)}
        if (
            not self.tiles
            or len(self.index) != len(self.tiles)
            or any(len(x) != 256 for x in self.tiles)
        ):
            raise ValueError("Expected a nonempty bank of distinct 16-square byte stamps")


def _order(values, limit):
    """Top A in descending order, with earlier pictures first on ties."""
    if limit >= len(values):
        return np.argsort(-values, kind="stable")
    cutoff = -np.partition(-values, limit - 1)[limit - 1]
    before = np.flatnonzero(values > cutoff)
    before = before[np.argsort(-values[before], kind="stable")]
    same = np.flatnonzero(values == cutoff)
    return np.concatenate((before, same[: limit - len(before)]))


def decide(
    bank: Bank,
    source: tuple[tuple[int, Glyph], ...],
    draws,
    starts,
    singles,
    controls,
    stop: Callable[[tuple[Route, ...]], tuple[float, ...]],
    *,
    limit=64,
    block=8,
    margin=MARGIN,
):
    """Pool exact pixels at *one* empty-history distribution.

    draws already contains the DRAW probability. starts contains LIFT times
    start probability, singles also includes the end-at-start probability.
    Arrays follow source order excluding roles. controls are halt, lookup and
    field. stop returns one conditional log HALT probability per route.
    Repeated copies can use one representative only when their feedback is
    identical. The neural adapter checks this property before pooling.
    """
    if (
        not isinstance(block, int)
        or isinstance(block, bool)
        or not 1 <= block <= 8
        or not isinstance(limit, int)
        or isinstance(limit, bool)
        or limit < 1
        or isinstance(margin, bool)
        or not isfinite(margin)
        or margin < 0
    ):
        raise ValueError("Invalid search budget or margin")
    lookup = {}
    groups = []
    previous = -1
    for i, (j, cell) in enumerate(source):
        if not isinstance(j, int) or isinstance(j, bool) or j <= previous or not isinstance(cell, Glyph):
            raise ValueError("Use page cells in source order")
        previous = j
        t = lookup.setdefault(key(cell), len(groups))
        if t == len(groups):
            groups.append([])
        groups[t].append(i)
    count = len(groups)
    size = count + len(bank.tiles)
    draws = _vector(draws, len(bank.tiles))
    starts = _vector(starts, len(source))
    singles = _vector(singles, len(source))
    controls = _vector(controls, 3)
    if (singles > starts + 1e-11).any():
        raise ArithmeticError("Single-copy score exceeds start score")
    first = log(float(np.exp(controls).sum() + np.exp(draws).sum() + np.exp(starts).sum()))
    if abs(first) > 1e-10:
        raise ArithmeticError("First-event law is not normalized")
    # A source cell can be identical to a drawing. Keep its address first,
    # retire the later duplicate, and retain *both* recurrent states.
    a = np.full(size, NIL)
    a[count:] = draws
    p = a.copy()
    top = a.copy()
    associations = {}
    cross = 0
    for i, occ in enumerate(groups):
        first = occ[0]
        d = bank.index.get(paper(source[first][1]))
        col = count + d if d is not None else None
        a[i] = float(np.logaddexp.reduce(singles[occ]))
        p[i] = float(np.logaddexp.reduce(starts[occ]))
        top[i] = float(np.max(singles[occ]))
        if col is not None:
            a[i] = np.logaddexp(a[i], draws[d])
            p[i] = np.logaddexp(p[i], draws[d])
            top[i] = max(top[i], draws[d])
            a[col] = p[col] = top[col] = NIL
            cross += 1
        associations[i] = d

    def paths(i):
        if i >= count:
            return [(Route("draw", i - count), float(draws[i - count]))]
        choices = [(Route("lift", source[o][0]), float(singles[o])) for o in groups[i]]
        idx = associations[i]
        if idx is not None:
            choices.append((Route("draw", idx), float(draws[idx])))
        return choices

    def routes(i):
        # Duplicated visible copies are closed with the same conditional
        # probability. Only evaluate that identical history once.
        if i >= count:
            return (Route("draw", i - count),)
        first = Route("lift", source[groups[i][0]][0])
        idx = associations[i]
        return (first,) if idx is None else (first, Route("draw", idx))

    def offer(i, kind):
        picture = source[groups[i][0]][1].anonymous() if i < count else square(bank.tiles[i - count])
        options = paths(i)

        def score(entry):
            route, mass = entry
            if kind == "prefix" and route.origin == "lift":
                return float(starts[slot[route.index]])
            if kind == "completed":
                return mass + cond[i, route.origin]
            return mass

        route = max(options, key=score)[0]
        value = {"prefix": p, "single": a, "individual": top, "completed": s}[kind][i]
        return Candidate(picture, route, float(value), len(options))

    outcomes = size - cross
    budget = min(limit, outcomes)
    order = _order(a, min(budget + 1, outcomes))
    s = np.full(size, NIL)
    slot = {addr: o for o, (addr, _) in enumerate(source)}
    cond = {}
    used = 0
    valid = False
    while used < budget:
        batch = order[used : min(used + block, budget)].tolist()
        tasks = [(i, r) for i in batch for r in routes(i)]
        probs = _vector(stop(tuple(r for _, r in tasks)), len(tasks))
        for (i, r), v in zip(tasks, probs, strict=True):
            cond[i, r.origin] = float(v)
        for i in batch:
            s[i] = np.logaddexp.reduce([v + cond[i, r.origin] for r, v in paths(i)])
        used += len(batch)
        lead = int(s.argmax())
        unseen = float(a[order[used]]) if used < outcomes else NIL
        next_best = max((float(s[i]) for i in order[:used] if i != lead), default=NIL)
        rival = max(unseen, next_best)
        valid = bool(s[lead] > rival + margin)
        if valid:
            break
    rest = p.copy()
    for i in order[:used]:
        rest[i] = _logdiff(float(p[i]), float(s[i]))
    global_rival = max(next_best, float(controls.max()), float(rest.max()))
    leader = offer(lead, "completed")
    return Decision(
        offer(int(top.argmax()), "individual"),
        offer(int(a.argmax()), "single"),
        offer(int(p.argmax()), "prefix"),
        leader,
        leader if valid else None,
        rival,
        global_rival,
        bool(valid and s[lead] > global_rival + margin),
        used,
        len(cond),
        outcomes,
        sum(len(grp) > 1 or associations[i] is not None for i, grp in enumerate(groups)),
        cross,
    )
