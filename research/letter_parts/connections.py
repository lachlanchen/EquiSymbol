"""Test the graph condition on every realized training window, without opening requests."""

from collections import Counter, deque
import json
import sys
import numpy as np
from . import batch, draw, study as s
from .study import c
from equisymbol.letter_parts import alphabet as a


def shortest(first, end, adjacency):
    layer = deque([(first, 0)])
    seen = set()
    while layer:
        node, n = layer.popleft()
        if node == end:
            return n
        if node not in seen:
            seen.add(node)
            layer.extend((v, n + 1) for v in adjacency[node] if v not in seen)
    return None


def check(gold, pool):
    assert not set(pool) & set(a.HELD)
    plain, sign = a.part(gold)
    links = {}
    for k in pool:
        b, m = a.part(k)
        lo, hi = (0, b), (1, m)
        links.setdefault(lo, set()).add(hi)
        links.setdefault(hi, set()).add(lo)
    length = shortest((0, plain), (1, sign), links)
    choices = []
    observed = {a.part(k): k for k in pool}
    for k in pool:
        b, m = a.part(k)
        if m == sign and b in pool and plain in pool and not a.part(b)[1]:
            choices.append((plain, b, k))
    choices.sort(key=lambda t: (-min(pool[v] for v in t), t))
    assert len(observed) == len(pool) and length == 3 and choices

    # Potentials for the sharpness example in the kernel certificate.
    def level(k):
        b, m = a.part(k)
        return (3 if b == plain else 1) - (0 if m == sign else 2)

    assert level(gold) == 3 and max(abs(level(v)) for v in pool) == 1
    return dict(
        distance=length,
        via_plain=len(choices),
        first=choices[0],
        counts=[pool[k] for k in choices[0]],
    )


def evidence(course, pin):
    doc = s.read("batches", course)
    ker = s.A / "kernel.json"
    lean = "research/formal/LetterParts.lean"
    audit = json.loads(c.check(ker, pin).read_bytes())
    assert audit["modules"][lean]["count"] == audit["count"] == 7
    c.check(lean, audit["modules"][lean]["source"])
    data = batch.load(doc)
    cuts = [("natural", data[:, : -draw.COVER, 1:]), ("together", data[:, :, 1:])]
    cases = {}
    for name, values in cuts:
        n = np.bincount(values.ravel(), minlength=a.COUNT)
        counts = Counter({a.SYMBOLS[k - 1]: int(n[k]) for k in np.flatnonzero(n)})
        recorded = Counter(doc["letters"])
        if name == "natural":
            recorded.subtract(doc["counts"]["balanced"]["letters"])
        assert int(n.sum()) == values.size and counts == recorded
        cases[name] = dict(
            orders=int(n.sum()),
            types=len(counts),
            letters={k: check(k, counts) for k in a.HELD},
        )
    return dict(
        cases=cases,
        course=course,
        kernel=pin,
        script=c.sha(s.R / "connections.py"),
        verified=True,
    )


if __name__ == "__main__":
    rec = evidence(*sys.argv[1:])
    print(rec["cases"]["natural"])
    print(c.save(s.A / "connections.json", rec))
