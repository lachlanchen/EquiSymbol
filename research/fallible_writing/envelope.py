"""Exact empirical maximisation of the chosen location reward, including ties."""

from __future__ import annotations
from collections import Counter
from dataclasses import dataclass
from equisymbol.visual_dialogue.fallible_writing import LEVELS, Channels


@dataclass(frozen=True)
class Span:
    first: int
    last: int
    site: int


def envelope(fields: Channels, levels=LEVELS):
    """Include both boundary points. Ties belong to the earlier site."""
    if not isinstance(levels, int) or isinstance(levels, bool) or levels < 1:
        raise ValueError("Positive lattice spacing required")
    # Each line is a tuple of slope, intercept, negative index. At equal
    # slope keep the highest intercept and resolve ties by source order.
    links = {}
    for i, (a, b) in enumerate(zip(fields.clue, fields.unrelated, strict=True)):
        t = links.get(b - a)
        if t is None or a * levels > t[0]:
            links[b - a] = (a * levels, i)
    stack = []
    for slope, (constant, i) in sorted(links.items()):
        while stack:
            s, m, b, j = stack[-1]
            # First lattice point where challenger i wins the comparison.
            num = b - constant + int(i > j)
            start = -((-num) // (slope - m))
            if start > s:
                break
            stack.pop()
        else:
            start = 0
        if start <= levels:
            stack.append((start, slope, constant, i))
    return [
        Span(lo, stack[t + 1][0] - 1 if t + 1 < len(stack) else levels, i)
        for t, (lo, _, _, i) in enumerate(stack)
    ]


def verify(fields: Channels, cells, levels=LEVELS):
    """Local linear certificates imply correctness at every integer between ends."""
    q = 0
    for cell in cells:
        if not (
            cell.first == q <= cell.last <= levels and 0 <= cell.site < len(fields.clue)
        ):
            raise ValueError("Not a partition")
        i = cell.site
        for k in set((cell.first, cell.last)):
            scores = [
                a * (levels - k) + b * k
                for a, b in zip(fields.clue, fields.unrelated, strict=True)
            ]
            if any(
                scores[j] > scores[i] or (j < i and scores[j] == scores[i])
                for j in range(len(scores))
            ):
                raise ValueError("Non-maximal endpoint or tie reversal")
        q = cell.last + 1
    if q != levels + 1:
        raise ValueError("Incomplete coverage")


def solve(items, levels=LEVELS):
    """Find the earliest global maximum of the number of correct decisions."""
    events = Counter()
    sizes = Counter()
    n = 0
    endpoints = [0, 0]
    for fields, reward in items:
        if len(reward) != len(fields.clue) or any(r not in (0, 1) for r in reward):
            raise ValueError("Expected one binary reward per site")
        cells = envelope(fields, levels)
        verify(fields, cells, levels)
        sizes[len(cells)] += 1
        n += 1
        endpoints[0] += int(reward[cells[0].site])
        endpoints[1] += int(reward[cells[-1].site])
        for cell in cells:
            hit = int(reward[cell.site])
            events[cell.first] += hit
            events[cell.last + 1] -= hit
    if not n:
        raise ValueError("No observations")
    count = 0
    ranges = []
    knots = sorted(events)
    for k, next_k in zip(knots, knots[1:]):
        count += events[k]
        if ranges and ranges[-1][2] == count:
            ranges[-1][1] = next_k - 1
        else:
            ranges.append([k, next_k - 1, count])
    if count + events[levels + 1] != 0 or endpoints != [ranges[0][-1], ranges[-1][-1]]:
        raise ArithmeticError("Events inconsistent with endpoints")
    best = max(x[2] for x in ranges)
    regions = [r[:2] for r in ranges if r[2] == best]
    k = regions[0][0]
    return dict(
        k=k,
        levels=levels,
        rate=k / levels,
        hits=best,
        endpoints=endpoints,
        sites_per_envelope={str(j): v for j, v in sorted(sizes.items())},
        questions=n,
        knots=len(knots) - 1,
        intervals=len(ranges),
        optimal_intervals=regions,
        optimal_values=sum(r - lo + 1 for lo, r in regions),
    )
