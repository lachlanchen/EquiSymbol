"""Rebuild the identified addresses by intersecting two pools of positions."""

from collections import Counter
import sys
import unicodedata
import numpy as np
from research.visual_dialogue import common as c
from . import assess as a


def match_codes(rec):
    t = rec["text"]
    if not t or t.isspace() or rec["stop"] not in ("close", "stop"):
        return []
    n = unicodedata.normalize("NFC", t)
    spaced = " ".join(n.split())
    low = "".join(chr(ord(ch) + 32) if "A" <= ch <= "Z" else ch for ch in spaced)
    return [(rec["visible"], t), t, n, n.strip(), spaced, low]


def independent(records):
    tokens = {k: match_codes(v) for k, v in records.items()}

    def find(level):
        pool = {}
        for k, seq in tokens.items():
            if seq and k[1] != "shuffle":
                pool.setdefault(seq[level], set()).add(k)
        return next(
            (
                group
                for group in pool.values()
                if all(sum(v == key for v, _ in group) > 1 for key in a.s.VIEWS)
            ),
            set(),
        )

    pos = {}
    groups = {}
    first = None
    order = [
        (v, m) for v in ("photograph", "typed") for m in ("ink", "original", "answer")
    ]
    new = [("typed", m) for m in ("original", "ink", "answer")]
    selected = None
    for idx, name in enumerate(a.LEVELS):
        hit = find(idx)
        if selected is None and hit:
            selected = next(k for k in (order if idx == 0 else new) if k in hit)
            first = name
        groups[name] = hit
        pos[name] = selected
    for name, (lft, rgt) in a.PAIRS.items():
        x, y = ("photograph", lft), ("typed", rgt)
        ok = tokens[x] and tokens[y] and tokens[x][-1] == tokens[y][-1]
        groups[name] = {x, y} if ok else set()
        pos[name] = y if ok else None
    x = ("typed", "original")
    pos["typed"] = x if tokens[x] else None
    return pos, groups, first


def main(pin):
    start = a.start("recount")
    report = c.read(a.A / "result.json", pin)
    b = report["bindings"]
    c.verify(b)
    samples, _ = a.s.source(
        *(b[str(a.s.photo.path(k))] for k in ("sealed", "result", "recount"))
    )
    old = c.consume(
        a.s.W / "rows.jsonl.gz",
        c.read(a.s.A / "result.json", b[str(a.s.A / "result.json")])["ledger"],
    )
    chosen = c.consume(a.LEDGER, report["ledger"])
    strata = Counter()
    conflicts = Counter()
    costs = Counter()
    counts = Counter()
    scores = {k: Counter() for k in a.LABEL}
    group = {}
    for i, ((credit, records), entry, before) in enumerate(
        zip(samples, chosen, old, strict=True)
    ):
        assert (
            entry["row"] == before["row"] == i
            and entry["photo"] == credit["photo"] == before["photo"]
        )
        pos, groups, first = independent(records)
        assert entry["first"] == first
        assert entry["selected"] == {
            k: "-".join(v) if v else None for k, v in pos.items()
        }

        def value(cell):
            if cell is None:
                return -1
            v, m = cell
            obs = credit["scores"][m][v]
            assert obs["usable"]
            return (0, 3, 6, 9)[obs["matched"]] if obs["matched"] < 4 else 10

        bucket = group.setdefault(credit["photo"], [0] + [0] * len(a.LABEL))
        bucket[0] += 1
        for j, k in enumerate(a.LABEL):
            v = value(pos[k])
            assert entry["credit"][k] == v
            scores[k][v] += 1
            bucket[j + 1] += (v - 8) if v != -1 else 0
        if first:
            strata[first, value(pos[first])] += 1
        for name, grouping in groups.items():
            split = len(set(map(value, grouping))) > 1
            assert entry["conflict"][name] == split
            conflicts[name] += split
        for name, (f, g) in a.PAIRS.items():
            costs[name] += sum(
                len(records[q]["feedback"]) for q in [("photograph", f), ("typed", g)]
            )
            counts[name] += 2
        for name in ("early", "full"):
            costs[name] += before["actions" if name == "early" else "all_actions"]
            counts[name] += len(before["calls"]) if name == "early" else 6
        counts["typed"] += 1
        costs["typed"] += len(records[("typed", "original")]["feedback"])
    assert len(group) == 3166 and i + 1 == 5000
    assert report["actions"] == dict(costs) and report["calls"] == dict(counts)
    assert report["conflict"] == dict(conflicts)
    for k in a.LEVELS:
        f = {p: cnt for (h, p), cnt in strata.items() if h == k}
        assert report["increment"][k] == dict(
            n=sum(f.values()),
            full=f.get(10, 0),
            zero=f.get(0, 0),
            tenths=sum(k * v for k, v in f.items()),
        )
    data = np.array(list(group.values()), dtype=np.int64)
    for j, k in enumerate(a.LABEL):
        q = scores[k]
        d = dict(
            issued=5000 - q[-1],
            full=q[10],
            zero=q[0],
            tenths=sum(v * z for v, z in q.items() if v > 0),
            n=5000,
        )
        assert report["totals"][k] == d
        assert (
            abs(data[:, j + 1].sum() / 10000 - report["metrics"][k]["value"]["mean"])
            < 1e-14
        )
    rng = np.random.Generator(np.random.PCG64(1200433))
    results = []
    for start_idx in range(0, 10000, 40):
        block = rng.integers(0, len(data), (40, len(data)))
        row = data[block].sum(1)
        results.append(row[:, 1:] / (2 * row[:, 0:1]))
    values = np.concatenate(results)
    err = 0.0
    for k in a.PAIRS:
        for j in a.CONTROL:
            lo, hi = np.quantile(
                values[:, a.LABEL.index(k)] - values[:, a.LABEL.index(j)],
                [0.025, 0.975],
            )
            t = report["metrics"][k + "-" + j]["value"]
            err = max(err, abs(t["lower"] - lo), abs(t["upper"] - hi))
    assert err < 1e-12
    pins = b | c.pins([a.A / "result.json", a.R / "recount.py"])
    c.verify(pins)
    print(
        c.save(
            a.A / "recount.json",
            dict(
                result=pin,
                bindings=pins,
                checked=5000,
                groups=len(data),
                intervals=15,
                max_drift=err,
                passed=report["passed"],
                cost=c.cost(start),
            ),
        )
    )


if __name__ == "__main__":
    main(*sys.argv[1:])
