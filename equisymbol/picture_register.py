"""Retain successive occurrences of pictures under a hard slot budget.

One retained edge saves a literal image record. Integer cut prices certify
maximum saved bytes independently of the path algorithm or edge tie order.
"""

from dataclasses import dataclass
from heapq import heappop, heappush
from itertools import accumulate
from collections import OrderedDict

SLOTS = 32


def integer(v):
    return isinstance(v, int) and not isinstance(v, bool)


@dataclass(frozen=True)
class Plan:
    keep: tuple[bool, ...]
    prices: tuple[int, ...]
    saved: int


def opportunities(shapes, cost):
    """Integers for unnamed pictures, None for the fixed repertoire."""
    last = {}
    for i, k in enumerate(shapes):
        if k is None:
            continue
        if (
            not integer(k)
            or k < 0
            or k >= len(cost)
            or not integer(cost[k])
            or cost[k] <= 0
        ):
            raise ValueError("Invalid picture address or byte cost")
        if k in last:
            yield last[k], i, cost[k]
        last[k] = i


def audit(shapes, cost, plan, slots=SLOTS):
    """Rebuild every reuse interval, peak occupancy and the dual bound."""
    n = len(shapes)
    if (
        not integer(slots)
        or not 0 <= slots <= SLOTS
        or len(plan.keep) != n
        or len(plan.prices) != n
        or not integer(plan.saved)
        or any(not isinstance(t, bool) for t in plan.keep)
        or any(not integer(p) or p < 0 for p in plan.prices)
    ):
        raise ValueError("Invalid register schedule")
    prices = list(accumulate(plan.prices, initial=0))
    loads = [0] * (n + 1)
    count = used = 0
    bound = prices[-1] * slots
    for a, b, w in opportunities(shapes, cost):
        bound += max(0, w - (prices[b] - prices[a]))
        if plan.keep[a]:
            loads[a] += 1
            loads[b] -= 1
            used += w
            count += 1
    peak = max(accumulate(loads))
    if count != sum(plan.keep) or peak > slots or used != plan.saved or bound != used:
        raise ValueError("Uncertified picture register schedule")
    return peak


def references(shapes, cost, slots=SLOTS):
    """Literal costs, an unbounded dictionary, and a fixed-size LRU dictionary."""
    if not integer(slots) or not 0 <= slots <= SLOTS:
        raise ValueError("Invalid register count")
    lru = OrderedDict()
    distinct = set()
    raw = all_once = recent = 0
    for k in shapes:
        if k is None:
            continue
        raw += cost[k]
        if k not in distinct:
            all_once += cost[k]
            distinct.add(k)
        if k in lru:
            lru.move_to_end(k)
        else:
            recent += cost[k]
            lru[k] = True
            if len(lru) > slots:
                lru.popitem(last=False)
    return raw, all_once, recent


def fit(shapes, cost, slots=SLOTS):
    """Integral min-cost paths over time. No graph library or float comparisons."""
    if not integer(slots) or not 0 <= slots <= SLOTS:
        raise ValueError("Invalid register count")
    n = len(shapes)
    wanted = [False] * n
    edges = list(opportunities(shapes, cost))
    # If every reuse already fits, zero cut prices attain the bound.
    delta = [0] * (n + 1)
    value = 0
    for a, b, w in edges:
        delta[a] += 1
        delta[b] -= 1
        value += w
        wanted[a] = True
    if max(accumulate(delta)) <= slots:
        return Plan(tuple(wanted), (0,) * n, value)

    graph = [[] for _ in range(n + 1)]

    def arc(i, j, cap, length):
        f = [j, cap, length, len(graph[j])]
        r = [i, 0, -length, len(graph[i])]
        graph[i].append(f)
        graph[j].append(r)
        return f

    # A spare unit of capacity on the chain leaves each forward arc
    # available in the final residual network. This makes cut prices >= 0.
    for i in range(n):
        arc(i, i + 1, slots + 1, 0)
    direct = [arc(a, b, 1, -w) for a, b, w in edges]

    # Shortest distances on the initial acyclic graph.
    pi = [0] * (n + 1)
    for i in range(n):
        for j, cap, length, _ in graph[i]:
            if cap:
                pi[j] = min(pi[j], pi[i] + length)
    remain = slots
    while remain:
        dist = [None] * (n + 1)
        prev = [None] * (n + 1)
        dist[0] = 0
        queue = [(0, 0)]
        while queue:
            d, i = heappop(queue)
            if d != dist[i]:
                continue
            for link in graph[i]:
                j, cap, length, rev = link
                if not cap:
                    continue
                step = length + pi[i] - pi[j]
                if step < 0:
                    raise ArithmeticError("Invalid residual lengths")
                candidate = d + step
                if dist[j] is None or candidate < dist[j]:
                    dist[j] = candidate
                    prev[j] = (i, link)
                    heappush(queue, (candidate, j))
        pi = [v + d for v, d in zip(pi, dist, strict=True)]
        amount = remain
        j = n
        while j:
            j, link = prev[j]
            amount = min(amount, link[1])
        j = n
        while j:
            i, link = prev[j]
            link[1] -= amount
            graph[j][link[3]][1] += amount
            j = i
        remain -= amount

    prices = tuple(pi[i] - pi[i + 1] for i in range(n))
    for (a, b, w), link in zip(edges, direct, strict=True):
        if link[1]:
            wanted[a] = False
            value -= w
    return Plan(tuple(wanted), prices, value)
